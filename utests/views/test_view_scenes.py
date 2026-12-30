## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest
from typing import Any

## third-party
import numpy
import pygame
from numpy.typing import NDArray

## local
from hlidskjalf.scene_types import FloatArray, OrbitCamera
from hlidskjalf.views.view_scenes import PIXEL_DIVISORS, SceneViewer

##
## === HELPERS
##


class GrayScene:
    """A scene that looks the same everywhere."""

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,  # pyright: ignore[reportUnusedParameter]
        ray_directions: FloatArray,
    ) -> FloatArray:
        return 0.5 * numpy.ones_like(ray_directions)


def make_viewer() -> SceneViewer:
    return SceneViewer(
        GrayScene(),
        camera=OrbitCamera(
            target=(0.0, 0.0, 0.0),
            distance=2.0,
            azimuth=0.0,
            elevation=0.0,
            field_of_view=1.0,
            num_pixels_x=64,
            num_pixels_z=48,
        ),
    )


##
## === TEST SUITE
##


class TestSceneViewer(unittest.TestCase):

    def test_drag_needs_left_button(
        self,
    ) -> None:
        viewer = make_viewer()
        viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(0, 0, 0),
            ),
        )
        self.assertEqual(viewer.camera.azimuth, 0.0)
        viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(1, 0, 0),
            ),
        )
        self.assertLess(viewer.camera.azimuth, 0.0)

    def test_scroll_up_moves_closer(
        self,
    ) -> None:
        viewer = make_viewer()
        viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEWHEEL,
                y=1,
            ),
        )
        self.assertLess(viewer.camera.distance, 2.0)

    def test_right_drag_pans(
        self,
    ) -> None:
        viewer = make_viewer()
        viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(0, 0, 1),
            ),
        )
        self.assertEqual(viewer.camera.azimuth, 0.0)
        self.assertLess(viewer.camera.target[0], 0.0)

    def test_escape_closes(
        self,
    ) -> None:
        viewer = make_viewer()
        viewer.handle_event(
            pygame.event.Event(
                pygame.KEYDOWN,
                key=pygame.K_ESCAPE,
            ),
        )
        self.assertFalse(viewer.is_open)

    def test_camera_info_follows_the_view(
        self,
    ) -> None:
        viewer = make_viewer()
        viewer.show_camera_info = True
        windows: list[NDArray[Any]] = []
        for _ in range(2):
            window = pygame.Surface((400, 300))
            viewer._add_camera_info(window)
            windows.append(pygame.surfarray.array3d(window))
            viewer.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        ## pygame puts the horizontal axis first
        self.assertTrue(numpy.all(windows[0][0, 0] > 0))
        self.assertTrue(numpy.all(windows[0][-1] == 0))
        self.assertTrue(numpy.any(windows[0] != windows[1]))

    def test_performance_is_shown_on_the_right_once_measured(
        self,
    ) -> None:
        viewer = make_viewer()
        window = pygame.Surface((400, 300))
        viewer._add_performance(window)
        self.assertTrue(numpy.all(pygame.surfarray.array3d(window) == 0))
        viewer.picture_times.add_picture(
            num_pixels_x=64,
            num_pixels_z=48,
            start_seconds=0.0,
            stop_seconds=0.1,
        )
        viewer._add_performance(window)
        pixel_values = pygame.surfarray.array3d(window)
        self.assertTrue(numpy.all(pixel_values[-1, 0] > 0))
        self.assertTrue(numpy.all(pixel_values[0] == 0))

    def test_slow_scene_moves_with_coarse_pictures(
        self,
    ) -> None:
        viewer = make_viewer()
        scroll_event = pygame.event.Event(pygame.MOUSEWHEEL, y=1)
        viewer.seconds_per_ray = 1e-9
        viewer.handle_event(scroll_event)
        self.assertEqual(viewer.level_index, len(PIXEL_DIVISORS) - 1)
        viewer.seconds_per_ray = 1.0
        viewer.handle_event(scroll_event)
        self.assertEqual(viewer.level_index, 0)

    def test_first_picture_covers_every_pixel(
        self,
    ) -> None:
        viewer = make_viewer()
        picture = viewer.compute_picture()
        assert picture is not None
        self.assertEqual(picture.shape, (48 // PIXEL_DIVISORS[0], 64 // PIXEL_DIVISORS[0], 3))
        numpy.testing.assert_allclose(picture, 0.5)

    def test_passes_are_averaged(
        self,
    ) -> None:
        viewer = SceneViewer(
            GrayScene(),
            camera=make_viewer().camera,
            num_passes=2,
        )
        viewer.level_index = len(PIXEL_DIVISORS) - 1
        dark_picture = numpy.zeros((48, 64, 3))
        numpy.testing.assert_array_equal(viewer.add_picture(dark_picture), 0.0)
        self.assertFalse(viewer.is_finished)
        numpy.testing.assert_array_equal(viewer.add_picture(dark_picture + 1.0), 0.5)
        self.assertTrue(viewer.is_finished)
        ## moving starts the average again
        viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEWHEEL,
                y=1,
            ),
        )
        self.assertFalse(viewer.is_finished)
        numpy.testing.assert_array_equal(viewer.summed_picture, 0.0)

    def test_new_scene_replaces_the_old_one(
        self,
    ) -> None:
        new_scene = GrayScene()
        waiting_scenes: list[GrayScene | None] = [None, new_scene]
        viewer = SceneViewer(
            GrayScene(),
            camera=make_viewer().camera,
            update_fn=waiting_scenes.pop,
        )
        viewer.level_index = len(PIXEL_DIVISORS) - 1
        viewer.add_picture(numpy.ones((48, 64, 3)))
        self.assertTrue(viewer.is_finished)
        viewer.update_scene()
        self.assertIs(viewer.scene, new_scene)
        self.assertFalse(viewer.is_finished)
        self.assertEqual(viewer.level_index, len(PIXEL_DIVISORS) - 1)
        ## with nothing new, the finished picture stays
        viewer.add_picture(numpy.ones((48, 64, 3)))
        viewer.update_scene()
        self.assertTrue(viewer.is_finished)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
