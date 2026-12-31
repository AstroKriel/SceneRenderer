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
from hlidskjalf import compute_intersections
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.scenes.volumes import wireframe
from hlidskjalf.scenes.volumes.volume_scene import TransferTable, VolumeScene
from hlidskjalf.scenes.volumes.wireframe import Wireframe

##
## === HELPERS
##

## a different length along each axis, and not centred on the origin
BOX: Box = Box(
    lower_corner=(0.0, -1.0, -3.0),
    upper_corner=(1.0, 1.0, 1.0),
)
LINE_WIDTH: float = 0.1
WIREFRAME: Wireframe = Wireframe(
    line_width=LINE_WIDTH,
    color=(0.0, 1.0, 0.0),
)


def make_scene() -> VolumeScene:
    """Make a scene with extinction 1 everywhere, where the gas glows red, the backdrop is blue, and the lines are green."""
    return VolumeScene(
        values=numpy.ones((2, 4, 8)),
        box=BOX,
        transfer_table=TransferTable(
            value_bounds=(0.0, 1.0),
            colors=numpy.tile([1.0, 0.0, 0.0], (2, 1)),
            extinctions=numpy.ones(2),
        ),
        backdrop=create_solid_backdrop((0.0, 0.0, 1.0)),
        wireframe=WIREFRAME,
    )


def compute_ray_color(
    scene: VolumeScene,
    *,
    ray_origin: tuple[float, float, float],
    ray_direction: tuple[float, float, float],
) -> FloatArray:
    direction = numpy.array(ray_direction)
    return scene.compute_ray_colors(
        ray_origin=numpy.array(ray_origin),
        ray_directions=(direction / numpy.linalg.norm(direction))[numpy.newaxis, :],
    )[0]


##
## === TEST SUITE
##


class TestWireframe_Edges(unittest.TestCase):

    def test_every_edge_is_met(
        self,
    ) -> None:
        lower_corners, upper_corners = wireframe.compute_edge_bounds(
            BOX,
            line_width=LINE_WIDTH,
        )
        centers = 0.5 * (lower_corners + upper_corners)
        self.assertEqual(
            len(
                numpy.unique(
                    centers,
                    axis=0,
                ),
            ),
            12,
        )
        ## the lengths of the four edges along each axis, and one line width where they overlap
        numpy.testing.assert_allclose(
            numpy.max(upper_corners - lower_corners, axis=1),
            numpy.repeat([1.0, 2.0, 4.0], 4) + LINE_WIDTH,
        )

    def test_matches_box_intervals(
        self,
    ) -> None:
        ray_directions = numpy.random.default_rng(1).normal(size=(20_000, 3))
        ray_directions /= numpy.linalg.norm(
            ray_directions,
            axis=1,
            keepdims=True,
        )
        ray_origin = numpy.array([0.4, -2.0, 0.3])
        lower_corners, upper_corners = wireframe.compute_edge_bounds(
            BOX,
            line_width=LINE_WIDTH,
        )
        expected_distances = numpy.full(ray_directions.shape[0], numpy.inf)
        for lower_corner, upper_corner in zip(lower_corners, upper_corners, strict=True):
            enter_distances, exit_distances = compute_intersections.compute_box_interval(
                ray_origin=ray_origin,
                ray_directions=ray_directions,
                box=Box(
                    lower_corner=tuple(lower_corner),
                    upper_corner=tuple(upper_corner),
                ),
            )
            enter_distances[exit_distances <= enter_distances] = numpy.inf
            expected_distances = numpy.minimum(expected_distances, enter_distances)
        self.assertGreater(int(numpy.count_nonzero(numpy.isfinite(expected_distances))), 100)
        numpy.testing.assert_allclose(
            wireframe.compute_wireframe_distances(
                ray_origin=ray_origin,
                ray_directions=ray_directions,
                box=BOX,
                line_width=LINE_WIDTH,
            ),
            expected_distances,
        )

    def test_bad_settings_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`line_width` must be positive"):
            dataclasses.replace(WIREFRAME, line_width=0.0)
        with self.assertRaisesRegex(ValueError, "`color\\[[0-2]\\]` must lie in"):
            dataclasses.replace(WIREFRAME, color=(0.0, 0.0, 2.0))

    def test_settings_of_the_wrong_kind_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`line_width` must be finite"):
            dataclasses.replace(WIREFRAME, line_width=float("inf"))
        with self.assertRaisesRegex(TypeError, "`line_width` must not be a boolean"):
            dataclasses.replace(WIREFRAME, line_width=True)
        with self.assertRaisesRegex(ValueError, "`color` must have length 3"):
            dataclasses.replace(WIREFRAME, color=(0.0, 0.0))


class TestWireframe_InVolume(unittest.TestCase):

    def test_front_edge_hides_everything(
        self,
    ) -> None:
        ray_color = compute_ray_color(
            make_scene(),
            ray_origin=(0.0, -3.0, 0.0),
            ray_direction=(0.0, 1.0, 0.0),
        )
        numpy.testing.assert_allclose(ray_color, [0.0, 1.0, 0.0])

    def test_back_edge_is_dimmed_by_the_gas_in_front(
        self,
    ) -> None:
        ## enters through the middle of the face at y = -1, and leaves through the edge at x = 1, y = 1
        ray_color = compute_ray_color(
            make_scene(),
            ray_origin=(0.0, -3.0, 0.0),
            ray_direction=(1.0, 4.0, 0.0),
        )
        ## it meets the bar half a line width before the face at y = 1
        path_length = (2.0 - 0.5 * LINE_WIDTH) * numpy.sqrt(17.0) / 4.0
        transmittance = numpy.exp(-path_length)
        numpy.testing.assert_allclose(ray_color, [1.0 - transmittance, transmittance, 0.0])

    def test_other_rays_are_unchanged(
        self,
    ) -> None:
        scene = make_scene()
        for ray_direction in [(0.5, 3.0, 0.0), (1.0, 0.0, 0.0)]:
            ray_colors = [
                compute_ray_color(
                    _scene,
                    ray_origin=(0.2, -3.0, 0.0),
                    ray_direction=ray_direction,
                ) for _scene in (scene, dataclasses.replace(scene, wireframe=None))
            ]
            numpy.testing.assert_array_equal(ray_colors[0], ray_colors[1])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
