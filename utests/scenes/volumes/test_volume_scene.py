## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.scenes.volumes import interpolate_grids
from hlidskjalf.scenes.volumes.volume_scene import TransferTable, VolumeScene

##
## === HELPERS
##

BOX: Box = Box(
    lower_corner=(-1.0, -1.0, -1.0),
    upper_corner=(1.0, 1.0, 1.0),
)


def make_scene(
    values: FloatArray,
) -> VolumeScene:
    """Make a scene where the value is the extinction, and everything glows red in front of blue."""
    return VolumeScene(
        values=values,
        box=BOX,
        transfer_table=TransferTable(
            value_bounds=(0.0, 1.0),
            colors=numpy.tile([1.0, 0.0, 0.0], (101, 1)),
            extinctions=numpy.linspace(0.0, 1.0, 101),
        ),
        backdrop=create_solid_backdrop((0.0, 0.0, 1.0)),
    )


##
## === TEST SUITE
##


class TestVolumeScene(unittest.TestCase):

    def test_uniform_cube_matches_beer_lambert(
        self,
    ) -> None:
        scene = make_scene(
            numpy.full(
                (4, 6, 8),
                0.5,
            ),
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([0.0, -3.0, 0.0]),
            ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
        )
        ## the path is 2 long, so the optical depth is 1
        numpy.testing.assert_allclose(ray_colors, [[1.0 - numpy.exp(-1.0), 0.0, numpy.exp(-1.0)]])

    def test_miss_shows_background(
        self,
    ) -> None:
        scene = make_scene(
            numpy.full(
                (4, 4, 4),
                0.5,
            ),
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([0.0, -3.0, 0.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )
        numpy.testing.assert_allclose(ray_colors, [[0.0, 0.0, 1.0]])

    def test_axes_are_not_swapped(
        self,
    ) -> None:
        ## only the cells at high x and low z are filled
        values = numpy.zeros((8, 8, 8))
        values[6:, :, :2] = 1.0
        scene = make_scene(values)
        ray_directions = numpy.array([[0.0, 1.0, 0.0]])
        for x_position, z_position, is_filled in [(0.9, -0.9, True), (-0.9, 0.9, False), (0.9, 0.9, False)]:
            ray_colors = scene.compute_ray_colors(
                ray_origin=numpy.array([x_position, -3.0, z_position]),
                ray_directions=ray_directions,
            )
            self.assertEqual(bool(ray_colors[0, 0] > 0.5), is_filled)

    def test_nan_is_rejected(
        self,
    ) -> None:
        values = numpy.zeros((4, 4, 4))
        values[1, 2, 3] = numpy.nan
        with self.assertRaisesRegex(ValueError, "NaN or infinite values; found 1 of 64"):
            make_scene(values)


class TestInterpolation(unittest.TestCase):

    def test_linear_field_is_exact(
        self,
    ) -> None:
        index_x, index_y, index_z = numpy.indices((4, 5, 6))
        values = 1.0 * index_x + 10.0 * index_y + 100.0 * index_z
        interpolated_value = interpolate_grids.interpolate_values(values, 1.25, 2.5, 3.75)
        self.assertAlmostEqual(interpolated_value, 1.25 + 25.0 + 375.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
