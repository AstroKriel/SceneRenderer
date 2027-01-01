## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

## a sum of this many waves is close to Gaussian, and still quick to add up
NUM_WAVES: int = 64
## which row of `BackdropParams.colors` holds which colour
ZENITH_ROW: int = 0
HORIZON_ROW: int = 1
GROUND_ROW: int = 2

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BackdropNoise:
    """
    A smooth, random pattern that brightens some directions and darkens others; it changes the brightness, not the hue.

    Fields
    ---
    - `width`:
        The typical size of a patch, in radians.

    - `strength`:
        The typical change in brightness, as a fraction. Above about 0.3, some patches become fully black.

    - `seed`:
        The same seed always gives the same pattern.
    """

    width: float = 0.3
    strength: float = 0.25
    seed: int = 1

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.width,
            param_name="width",
            require_positive=True,
            allow_zero=False,
        )
        validate_types.ensure_finite_scalar(
            param=self.strength,
            param_name="strength",
            require_positive=True,
        )


class BackdropParams(NamedTuple):
    """
    What the compiled loops need to know about a backdrop.

    Fields
    ---
    - `colors`:
        Shape (3, 3); one colour in each of the rows named by `ZENITH_ROW`, `HORIZON_ROW` and `GROUND_ROW`. Compiled parallel loops cannot take a tuple inside a tuple, so this is one array.

    - `wave_vectors`:
        Shape (num_waves, 3); there are no waves if there is no noise.

    - `wave_phases`:
        Shape (num_waves,).
    """

    colors: NDArray[Any]
    falloff: float
    wave_vectors: NDArray[Any]
    wave_phases: NDArray[Any]
    wave_amplitude: float


@dataclass(frozen=True)
class Backdrop:
    """
    What surrounds a scene: a colour for each direction, fixed in space and infinitely far away.

    Rotating the camera shows another part of it. Zooming and panning do not, because it is too far away for that to matter. Colours are red, green, and blue, and may be brighter than 1.

    Fields
    ---
    - `ground_color`:
        The colour of every direction below the horizon; `None` continues the colour of the horizon.

    - `falloff`:
        How quickly the colour of the horizon gives way to that of the zenith; larger keeps it closer to the horizon.

    - `backdrop_noise`:
        `None` leaves it out. A gradient looks the same all the way around, so rotating sideways only shows in the backdrop if it has noise.
    """

    zenith_color: Vector
    horizon_color: Vector
    ground_color: Vector | None = None
    falloff: float = 3.5
    backdrop_noise: BackdropNoise | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.falloff,
            param_name="falloff",
            require_positive=True,
        )

    @cached_property
    def params(
        self,
    ) -> BackdropParams:
        """The same backdrop, in the form that `compute_backdrop_color` takes."""
        wave_vectors, wave_phases = _generate_waves(self.backdrop_noise)
        if self.ground_color is None:
            ground_color = self.horizon_color
        else:
            ground_color = self.ground_color
        if self.backdrop_noise is None:
            wave_amplitude = 0.0
        else:
            ## the average of cos^2 is a half, so this makes the standard deviation equal to `strength`
            wave_amplitude = self.backdrop_noise.strength * math.sqrt(2.0 / NUM_WAVES)
        return BackdropParams(
            colors=numpy.array(
                [
                    self.zenith_color,
                    self.horizon_color,
                    ground_color,
                ],
                dtype=numpy.float64,
            ),
            falloff=self.falloff,
            wave_vectors=wave_vectors,
            wave_phases=wave_phases,
            wave_amplitude=wave_amplitude,
        )

    def compute_colors(
        self,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour in each direction; unit vectors of shape (num_rays, 3) in, colours of the same shape out."""
        return _compute_backdrop_colors(ray_directions, self.params)


def create_solid_backdrop(
    color: Vector,
    *,
    backdrop_noise: BackdropNoise | None = None,
) -> Backdrop:
    """Create a backdrop with the same colour in every direction."""
    return Backdrop(
        zenith_color=color,
        horizon_color=color,
        backdrop_noise=backdrop_noise,
    )


##
## === NOISE
##


def _generate_waves(
    backdrop_noise: BackdropNoise | None,
) -> tuple[FloatArray, FloatArray]:
    """
    Generate waves that run through space in random directions; their sum is the noise.

    The pattern is read off where a direction meets a sphere of radius 1, so it has no seam and no poles. Wave vectors drawn from a Gaussian make the correlation between two points a Gaussian of the distance between them, with `width` as its standard deviation.
    """
    if backdrop_noise is None:
        return numpy.zeros((0, 3)), numpy.zeros(0)
    else:
        random_generator = numpy.random.default_rng(backdrop_noise.seed)
        wave_vectors = random_generator.normal(
            scale=1.0 / backdrop_noise.width,
            size=(NUM_WAVES, 3),
        )
        wave_phases = random_generator.uniform(
            high=2.0 * math.pi,
            size=NUM_WAVES,
        )
        return wave_vectors, wave_phases


##
## === COMPILED LOOPS
##


@numba.njit(error_model="numpy")
def compute_backdrop_color(
    direction: Vector,
    backdrop_params: BackdropParams,
) -> Vector:
    """Compute the colour in one direction, a unit vector. It is compiled, so that other compiled loops can call it."""
    brightness = 1.0
    for wave_index in range(backdrop_params.wave_phases.shape[0]):
        brightness += backdrop_params.wave_amplitude * numpy.cos(
            backdrop_params.wave_vectors[wave_index, 0] * direction[0] +
            backdrop_params.wave_vectors[wave_index, 1] * direction[1] +
            backdrop_params.wave_vectors[wave_index, 2] * direction[2] +
            backdrop_params.wave_phases[wave_index],
        )
    brightness = max(brightness, 0.0)
    colors = backdrop_params.colors
    ## above 0 is above the horizon
    sin_elevation = direction[2]
    if sin_elevation < 0.0:
        return (
            brightness * colors[GROUND_ROW, 0],
            brightness * colors[GROUND_ROW, 1],
            brightness * colors[GROUND_ROW, 2],
        )
    else:
        horizon_weight = numpy.exp(-backdrop_params.falloff * sin_elevation)
        zenith_weight = 1.0 - horizon_weight
        return (
            brightness * (zenith_weight * colors[ZENITH_ROW, 0] + horizon_weight * colors[HORIZON_ROW, 0]),
            brightness * (zenith_weight * colors[ZENITH_ROW, 1] + horizon_weight * colors[HORIZON_ROW, 1]),
            brightness * (zenith_weight * colors[ZENITH_ROW, 2] + horizon_weight * colors[HORIZON_ROW, 2]),
        )


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_backdrop_colors(
    ray_directions: NDArray[Any],
    backdrop_params: BackdropParams,
) -> NDArray[Any]:
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.empty((num_rays, 3))
    for ray_index in numba.prange(num_rays):
        color = compute_backdrop_color(
            (ray_directions[ray_index, 0], ray_directions[ray_index, 1], ray_directions[ray_index, 2]),
            backdrop_params,
        )
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] = color[channel_index]
    return ray_colors


## } MODULE
