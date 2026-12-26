## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.backdrop import Backdrop, BackdropNoise, create_solid_backdrop
from hlidskjalf.mirror_ball import MirrorBallScene
from hlidskjalf.scene_types import Ball, OrbitCamera

##
## === HELPERS
##

BALL: Ball = Ball(
    center=(0.3, -0.2, 0.5),
    radius=1.5,
)


def make_camera(
    *,
    azimuth: float,
    elevation: float,
) -> OrbitCamera:
    return OrbitCamera(
        target=BALL.center,
        distance=5.0,
        azimuth=azimuth,
        elevation=elevation,
        field_of_view=0.9,
        num_pixels_x=41,
        num_pixels_z=41,
    )


##
## === TEST SUITE
##


class TestMirrorBall(unittest.TestCase):

    def test_reflections_match_exact_answer(
        self,
    ) -> None:
        """
        A ray that would pass the centre at distance b meets the surface at an angle i, where sin(i) = b / radius, and turns by pi - 2i, away from the centre.
        """
        scene = MirrorBallScene(
            ball=BALL,
            backdrop=create_solid_backdrop((1.0, 1.0, 1.0)),
        )
        for azimuth, elevation in [(0.0, 0.0), (1.1, 0.4), (4.0, -1.2)]:
            camera = make_camera(
                azimuth=azimuth,
                elevation=elevation,
            )
            ray_origin = create_camera_rays.compute_camera_position(camera)
            ray_directions = create_camera_rays.create_camera_rays(camera)
            final_directions, _ = scene.follow_rays(
                ray_origin=ray_origin,
                ray_directions=ray_directions,
            )
            offset = numpy.array(BALL.center) - ray_origin
            ## from the centre of the ball to the closest point of each ray
            closest_offsets = (ray_directions @ offset)[:, numpy.newaxis] * ray_directions - offset
            miss_distances = numpy.linalg.norm(closest_offsets, axis=1)
            hits_ball = miss_distances < BALL.radius
            is_central = miss_distances < 1e-9
            self.assertEqual(int(numpy.count_nonzero(is_central)), 1)
            numpy.testing.assert_allclose(final_directions[is_central], -ray_directions[is_central])
            is_checked = hits_ball & ~is_central
            outward_directions = closest_offsets[is_checked] / miss_distances[is_checked, numpy.newaxis]
            turn_angles = math.pi - 2.0 * numpy.arcsin(miss_distances[is_checked] / BALL.radius)
            expected_directions = (
                numpy.cos(turn_angles)[:, numpy.newaxis] * ray_directions[is_checked] +
                numpy.sin(turn_angles)[:, numpy.newaxis] * outward_directions
            )
            numpy.testing.assert_allclose(
                final_directions[is_checked],
                expected_directions,
                atol=1e-12,
            )
            numpy.testing.assert_array_equal(final_directions[~hits_ball], ray_directions[~hits_ball])

    def test_backdrop_stays_put_when_camera_moves(
        self,
    ) -> None:
        ## the middle of the ball shows what is behind the viewer, so a viewer on the other side sees it directly
        backdrop = Backdrop(
            zenith_color=(0.2, 0.4, 0.8),
            horizon_color=(0.9, 0.5, 0.2),
            noise=BackdropNoise(),
        )
        scene = MirrorBallScene(
            ball=BALL,
            backdrop=backdrop,
            reflectance=(1.0, 1.0, 1.0),
        )
        for azimuth in (0.0, 0.7, 2.5):
            camera = make_camera(
                azimuth=azimuth,
                elevation=0.3,
            )
            _, forward, _ = create_camera_rays.compute_camera_axes(camera)
            mirrored_color = scene.compute_ray_colors(
                ray_origin=create_camera_rays.compute_camera_position(camera),
                ray_directions=forward[numpy.newaxis, :],
            )
            numpy.testing.assert_allclose(
                mirrored_color,
                backdrop.compute_colors(-forward[numpy.newaxis, :]),
                rtol=1e-9,
            )

    def test_reflectance_dims_only_the_ball(
        self,
    ) -> None:
        scene = MirrorBallScene(
            ball=BALL,
            backdrop=create_solid_backdrop((1.0, 1.0, 1.0)),
            reflectance=(0.9, 0.6, 0.3),
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([0.3, -6.0, 0.5]),
            ray_directions=numpy.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        )
        numpy.testing.assert_allclose(ray_colors, [[0.9, 0.6, 0.3], [1.0, 1.0, 1.0]])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
