## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.scenes.surfaces import light_types

##
## === TEST SUITE
##


class TestLightSource(unittest.TestCase):

    def test_angles_match_the_camera(
        self,
    ) -> None:
        for azimuth, elevation in [(0.0, 0.0), (0.6, 0.3), (4.0, -1.2)]:
            light_source = light_types.LightSource(
                azimuth=azimuth,
                elevation=elevation,
                distance=2.5,
            )
            orbital_camera = OrbitalCamera(
                target=(0.0, 0.0, 0.0),
                distance=2.5,
                azimuth=azimuth,
                elevation=elevation,
                field_of_view=1.0,
                num_pixels_x=1,
                num_pixels_z=1,
            )
            numpy.testing.assert_allclose(
                light_source.compute_position(),
                create_camera_rays.compute_camera_position(orbital_camera),
                atol=1e-12,
            )

    def test_target_shifts_the_position(
        self,
    ) -> None:
        light_source = light_types.LightSource()
        shifted_light_source = light_types.LightSource(target=(1.0, -2.0, 3.0))
        numpy.testing.assert_allclose(
            numpy.subtract(shifted_light_source.compute_position(), light_source.compute_position()),
            (1.0, -2.0, 3.0),
        )

    def test_rejects_impossible_light(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`color\\[1\\]`"):
            light_types.LightSource(color=(1.0, 1.2, 0.0))
        with self.assertRaisesRegex(ValueError, "`brightness`"):
            light_types.LightSource(brightness=-0.1)


class TestLighting(unittest.TestCase):

    def test_occlusion_distance_must_be_positive(
        self,
    ) -> None:
        light_types.Lighting(occlusion_distance=None)
        for occlusion_distance in (0.0, -1.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "`occlusion_distance`"):
                light_types.Lighting(occlusion_distance=occlusion_distance)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
