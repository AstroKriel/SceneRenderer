## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Sequence
from dataclasses import dataclass, field

## third-party
import numpy

## local
from hlidskjalf.backdrop import Backdrop, create_solid_backdrop
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.surfaces import _follow_rays
from hlidskjalf.scenes.surfaces.light_types import (
    Lighting,
    LightSource,
    LightTransmittanceFn,
)
from hlidskjalf.scenes.surfaces.surface_types import Surface, TracedRays

##
## === GLOBAL PARAMS
##

BLACK_BACKDROP: Backdrop = create_solid_backdrop((0.0, 0.0, 0.0))

##
## === VALIDATION
##


def _ensure_light_sources_are_outside(
    *,
    light_sources: Sequence[LightSource],
    surfaces: Sequence[Surface],
) -> None:
    for light_index, light_source in enumerate(light_sources):
        light_position = light_source.compute_position()
        for surface_index, surface in enumerate(surfaces):
            center_distance = math.dist(light_position, surface.bounding_ball.center)
            if not center_distance > surface.bounding_ball.radius:
                raise ValueError(
                    f"`light_sources` must be outside the `bounding_ball` of every surface; light source {light_index} is"
                    f" {center_distance} from the centre of the ball of surface {surface_index}, which has a radius"
                    f" of {surface.bounding_ball.radius}. Give it a larger `distance`.",
                )


##
## === DATA TYPES
##


@dataclass(frozen=True)
class SurfaceScene:
    """
    One or more surfaces, lit by any number of light sources in front of a backdrop; they shadow and reflect each other.

    The backdrop is seen behind the surfaces and in their reflections, but does not light them: ambient light is set in `lighting`.

    Fields
    ---
    - `surfaces`:
        At least one; their order makes no difference, and they may touch or overlap.

    - `light_sources`:
        One white light if left out. Each adds a check for shadows at every point, so pictures take longer with more of them. Without any, only ambient light and glows are left.

    - `light_transmittance_fn`:
        Dims the light sources by something that is not a surface, such as a cloud, on top of the shadows that surfaces cast. It leaves ambient light alone, and need not be compiled. `None` dims nothing.

    - `hit_tolerance`:
        How close a ray must get to count as a hit, as a fraction of the distance it has travelled.

    - `random_generator`:
        Tilts the mirrored rays, for a glossiness below 1. It moves on with every picture, so that no two have the same noise.
    """

    surfaces: Sequence[Surface]
    light_sources: Sequence[LightSource] = (LightSource(), )
    lighting: Lighting = Lighting()
    light_transmittance_fn: LightTransmittanceFn | None = None
    backdrop: Backdrop = BLACK_BACKDROP
    hit_tolerance: float = 5e-4
    random_generator: numpy.random.Generator = field(default_factory=lambda: numpy.random.default_rng(0))

    def __post_init__(
        self,
    ) -> None:
        ## copies that cannot change, so that the checks below stay true
        object.__setattr__(self, "surfaces", tuple(self.surfaces))
        object.__setattr__(self, "light_sources", tuple(self.light_sources))
        num_surfaces = len(self.surfaces)
        if num_surfaces == 0:
            raise ValueError("`surfaces` must hold at least one surface.")
        if not self.hit_tolerance > 0.0:
            raise ValueError(f"`hit_tolerance` must be positive; got {self.hit_tolerance}.")
        _ensure_light_sources_are_outside(
            light_sources=self.light_sources,
            surfaces=self.surfaces,
        )

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour seen along each ray, which may be brighter than 1; shape (num_rays, 3)."""
        return self.trace_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        ).colors

    def trace_rays(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> TracedRays:
        """Compute the colour seen along each ray, and the distance to the surface that it hits first."""
        num_rays: int = ray_directions.shape[0]
        return _follow_rays.trace_rays(
            surfaces=self.surfaces,
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            light_sources=self.light_sources,
            lighting=self.lighting,
            light_transmittance_fn=self.light_transmittance_fn,
            backdrop=self.backdrop,
            hit_tolerance=self.hit_tolerance,
            ray_seeds=self.random_generator.integers(
                low=0,
                high=2**32,
                size=num_rays,
            ),
        )


## } MODULE
