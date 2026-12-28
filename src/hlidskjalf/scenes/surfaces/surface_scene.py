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
from hlidskjalf.scenes.surfaces.light_types import Lighting, LightSource
from hlidskjalf.scenes.surfaces.surface_types import Surface

##
## === GLOBAL PARAMS
##

BLACK_BACKDROP: Backdrop = create_solid_backdrop((0.0, 0.0, 0.0))

##
## === VALIDATION
##


def _ensure_light_source_is_outside(
    *,
    light_source: LightSource,
    surfaces: Sequence[Surface],
) -> None:
    light_position = light_source.compute_position()
    for surface_index, surface in enumerate(surfaces):
        center_distance = math.dist(light_position, surface.bounds.center)
        if not center_distance > surface.bounds.radius:
            raise ValueError(
                f"`light_source` must be outside the `bounds` of every surface; it is {center_distance} from the centre"
                f" of the bounds of surface {surface_index}, which have a radius of {surface.bounds.radius}. Pass a"
                f" `LightSource` with a larger `distance`.",
            )


##
## === DATA TYPES
##


@dataclass(frozen=True)
class SurfaceScene:
    """
    One or more surfaces, lit by one light source in front of a backdrop; they shadow and reflect each other.

    The backdrop is seen behind the surfaces and in their reflections, but does not light them: ambient light is set in `lighting`.

    Fields
    ---
    - `surfaces`:
        At least one; their order makes no difference, and they may touch or overlap.

    - `hit_tolerance`:
        How close a ray must get to count as a hit, as a fraction of the distance it has travelled.

    - `random_generator`:
        Tilts the mirrored rays, for a glossiness below 1. It moves on with every picture, so that no two have the same noise.
    """

    surfaces: Sequence[Surface]
    light_source: LightSource = LightSource()
    lighting: Lighting = Lighting()
    backdrop: Backdrop = BLACK_BACKDROP
    hit_tolerance: float = 5e-4
    random_generator: numpy.random.Generator = field(default_factory=lambda: numpy.random.default_rng(0))

    def __post_init__(
        self,
    ) -> None:
        ## a copy that cannot change, so that the checks below stay true
        object.__setattr__(self, "surfaces", tuple(self.surfaces))
        if len(self.surfaces) == 0:
            raise ValueError("`surfaces` must hold at least one surface.")
        if not self.hit_tolerance > 0.0:
            raise ValueError(f"`hit_tolerance` must be positive; got {self.hit_tolerance}.")
        _ensure_light_source_is_outside(
            light_source=self.light_source,
            surfaces=self.surfaces,
        )

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour seen along each ray, which may be brighter than 1; shape (num_rays, 3)."""
        return _follow_rays.compute_ray_colors(
            surfaces=self.surfaces,
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            light_position=self.light_source.compute_position(),
            lighting=self.lighting,
            backdrop=self.backdrop,
            hit_tolerance=self.hit_tolerance,
            ray_seeds=self.random_generator.integers(
                low=0,
                high=2**32,
                size=ray_directions.shape[0],
            ),
        )


## } MODULE
