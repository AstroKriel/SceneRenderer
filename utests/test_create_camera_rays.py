## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import OrbitalCamera

##
## === HELPERS
##


def make_camera(
    *,
    azimuth: float = 0.0,
    elevation: float = 0.0,
    num_pixels_x: int = 2,
    num_pixels_z: int = 2,
) -> OrbitalCamera:
    return OrbitalCamera(
        target=(1.0, 2.0, 3.0),
        distance=5.0,
        azimuth=azimuth,
        elevation=elevation,
        field_of_view=0.5 * numpy.pi,
        num_pixels_x=num_pixels_x,
        num_pixels_z=num_pixels_z,
    )


##
## === TEST SUITE
##


class TestCameraPosition(unittest.TestCase):

    def _check_position(
        self,
        *,
        orbital_camera: OrbitalCamera,
        expected: list[float],
    ) -> None:
        camera_position = create_camera_rays.compute_camera_position(orbital_camera)
        numpy.testing.assert_allclose(camera_position, expected, atol=1e-12)

    def test_start_is_on_negative_y_side(
        self,
    ) -> None:
        self._check_position(
            orbital_camera=make_camera(),
            expected=[1.0, -3.0, 3.0],
        )

    def test_quarter_turn_moves_to_positive_x_side(
        self,
    ) -> None:
        self._check_position(
            orbital_camera=make_camera(azimuth=0.5 * numpy.pi),
            expected=[6.0, 2.0, 3.0],
        )

    def test_full_elevation_is_overhead(
        self,
    ) -> None:
        self._check_position(
            orbital_camera=make_camera(elevation=0.5 * numpy.pi),
            expected=[1.0, 2.0, 8.0],
        )

    def test_field_of_view_must_be_between_the_bounds(
        self,
    ) -> None:
        for field_of_view in (0.0, numpy.pi):
            with self.subTest(field_of_view=field_of_view):
                with self.assertRaisesRegex(ValueError, "`field_of_view` must lie in"):
                    dataclasses.replace(make_camera(), field_of_view=field_of_view)


class TestCameraRays(unittest.TestCase):

    def test_directions_are_unit_vectors(
        self,
    ) -> None:
        ray_directions = create_camera_rays.create_camera_rays(
            make_camera(
                azimuth=0.7,
                elevation=0.3,
                num_pixels_x=6,
                num_pixels_z=4,
            ),
        )
        self.assertEqual(ray_directions.shape, (24, 3))
        numpy.testing.assert_allclose(numpy.linalg.norm(ray_directions, axis=1), 1.0)

    def test_order_and_angles(
        self,
    ) -> None:
        ## with 2 x 2 pixels and a 90 degree view, pixel centres sit half way to each edge
        ray_directions = create_camera_rays.create_camera_rays(make_camera())
        scaled_directions = ray_directions / ray_directions[:, 1:2]
        expected_directions = [[-0.5, 1.0, 0.5], [0.5, 1.0, 0.5], [-0.5, 1.0, -0.5], [0.5, 1.0, -0.5]]
        numpy.testing.assert_allclose(scaled_directions, expected_directions, atol=1e-12)

    def test_pixels_are_square(
        self,
    ) -> None:
        ray_directions = create_camera_rays.create_camera_rays(
            make_camera(
                num_pixels_x=4,
                num_pixels_z=2,
            ),
        )
        scaled_directions = ray_directions / ray_directions[:, 1:2]
        numpy.testing.assert_allclose(scaled_directions[:4, 0], [-1.5, -0.5, 0.5, 1.5])

    def test_center_pixel_looks_at_target(
        self,
    ) -> None:
        ## the last case looks straight down, where a camera built from a global up direction breaks
        for azimuth, elevation in [(0.7, 0.3), (-2.0, -1.1), (0.4, 0.5 * numpy.pi)]:
            with self.subTest(
                    azimuth=azimuth,
                    elevation=elevation,
            ):
                orbital_camera = make_camera(
                    azimuth=azimuth,
                    elevation=elevation,
                    num_pixels_x=3,
                    num_pixels_z=3,
                )
                camera_position = create_camera_rays.compute_camera_position(orbital_camera)
                center_direction = create_camera_rays.create_camera_rays(orbital_camera)[4]
                numpy.testing.assert_allclose(
                    camera_position + orbital_camera.distance * center_direction,
                    orbital_camera.target,
                    atol=1e-12,
                )

    def test_picture_stays_upright(
        self,
    ) -> None:
        ray_directions = create_camera_rays.create_camera_rays(
            make_camera(
                azimuth=2.5,
                elevation=0.4,
            ),
        )
        top_left, top_right, bottom_left, _ = ray_directions
        self.assertGreater(top_left[2], bottom_left[2])
        self.assertAlmostEqual(float(top_left[2]), float(top_right[2]))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
