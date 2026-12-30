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
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from hlidskjalf.views import render_pictures

##
## === HELPERS
##

ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.0,
    azimuth=0.0,
    elevation=0.0,
    field_of_view=1.0,
    num_pixels_x=2,
    num_pixels_z=2,
)


class EdgeScene:
    """White to the right of a slanted line, and black to the left; the line covers half of the picture."""

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,  # pyright: ignore[reportUnusedParameter]
        ray_directions: FloatArray,
    ) -> FloatArray:
        is_right = ray_directions[:, 0] > 0.3 * ray_directions[:, 2]
        return numpy.repeat(is_right.astype(float)[:, numpy.newaxis], 3, axis=1)


##
## === TEST SUITE
##


class TestRenderPicture(unittest.TestCase):

    def test_passes_smooth_an_edge(
        self,
    ) -> None:
        one_pass = render_pictures.render_picture(EdgeScene(), orbital_camera=ORBITAL_CAMERA)
        many_passes = render_pictures.render_picture(
            EdgeScene(),
            orbital_camera=ORBITAL_CAMERA,
            num_passes=400,
        )
        numpy.testing.assert_array_equal(one_pass[:, :, 0], [[0.0, 1.0], [0.0, 1.0]])
        ## in the top row the line leans over a triangle with a width of 0.3 pixels, so it hides 0.15 of the right pixel
        numpy.testing.assert_allclose(many_passes[:, :, 0], [[0.0, 0.85], [0.15, 1.0]], atol=0.01)

    def test_shifts_cover_the_pixel_evenly(
        self,
    ) -> None:
        pixel_shifts = numpy.array([create_camera_rays.compute_pixel_shift(_index) for _index in range(256)])
        self.assertEqual(tuple(pixel_shifts[0]), (0.0, 0.0))
        self.assertLessEqual(float(numpy.max(numpy.abs(pixel_shifts))), 0.5)
        numpy.testing.assert_allclose(numpy.mean(pixel_shifts, axis=0), 0.0, atol=0.01)
        ## a uniform spread over a width of 1 has a variance of 1/12
        numpy.testing.assert_allclose(numpy.var(pixel_shifts, axis=0), 1.0 / 12.0, atol=0.003)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
