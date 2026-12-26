## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy
from numpy.typing import NDArray

## local
from hlidskjalf import compute_intersections
from hlidskjalf.backdrop import Backdrop
from hlidskjalf.scene_types import Ball, FloatArray

##
## === REFLECTION
##


def reflect_directions(
    ray_directions: FloatArray,
    *,
    surface_normals: FloatArray,
) -> FloatArray:
    """Turn each direction around, as a mirror does; both have shape (num_rays, 3) and are unit vectors."""
    ## flip the part that runs into the surface, and keep the part that runs along it
    normal_parts = numpy.sum(
        ray_directions * surface_normals,
        axis=1,
        keepdims=True,
    )
    return ray_directions - 2.0 * normal_parts * surface_normals


##
## === A BALL THAT REFLECTS ITS BACKDROP
##


@dataclass(frozen=True)
class MirrorBallScene:
    """
    A mirror ball in front of a backdrop, for seeing what a backdrop looks like all around; the viewer must be outside the ball.

    Fields
    ---
    - `reflectance`:
        The fraction of red, green, and blue that the mirror returns. A perfect mirror has no visible edge, because light that grazes it hardly turns.
    """

    ball: Ball
    backdrop: Backdrop
    reflectance: tuple[float, float, float] = (0.85, 0.85, 0.85)

    def follow_rays(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> tuple[FloatArray, NDArray[numpy.bool_]]:
        """Compute the direction in which each ray ends up, and whether it hit the ball on the way."""
        enter_distances, exit_distances = compute_intersections.compute_ball_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            ball=self.ball,
        )
        hits_ball = exit_distances > enter_distances
        hit_directions = ray_directions[hits_ball]
        hit_positions = ray_origin + enter_distances[hits_ball, numpy.newaxis] * hit_directions
        ## a ray that misses keeps going, and one that hits goes where the mirror sends it
        final_directions = ray_directions.copy()
        final_directions[hits_ball] = reflect_directions(
            hit_directions,
            surface_normals=(hit_positions - numpy.array(self.ball.center)) / self.ball.radius,
        )
        return final_directions, hits_ball

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour that arrives along each ray; shape (num_rays, 3)."""
        final_directions, hits_ball = self.follow_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )
        ray_colors = self.backdrop.compute_colors(final_directions)
        ray_colors[hits_ball] *= numpy.array(self.reflectance)
        return ray_colors


## } MODULE
