## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import os
import time
import unittest

from typing import Any
from unittest import mock

## third-party
import numpy
import pygame

from numpy.typing import NDArray

## local
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from hlidskjalf.views.view_scenes import PIXEL_DIVISORS, SceneViewer

##
## === GLOBAL PARAMS
##

START_SECONDS: float = 0.5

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


class SlowToStartScene(GrayScene):
    """A scene that works something out before its first ray."""

    def __init__(
        self,
    ) -> None:
        self.is_ready: bool = False

    def compute_ray_colors(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        if not self.is_ready:
            time.sleep(START_SECONDS)
            self.is_ready = True
        return super().compute_ray_colors(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )


def make_scene_viewer() -> SceneViewer:
    return SceneViewer(
        GrayScene(),
        orbital_camera=OrbitalCamera(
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
        scene_viewer = make_scene_viewer()
        scene_viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(0, 0, 0),
            ),
        )
        self.assertEqual(scene_viewer.orbital_camera.azimuth, 0.0)
        scene_viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(1, 0, 0),
            ),
        )
        self.assertLess(scene_viewer.orbital_camera.azimuth, 0.0)

    def test_scroll_up_moves_closer(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        self.assertLess(scene_viewer.orbital_camera.distance, 2.0)

    def test_right_drag_pans(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.handle_event(
            pygame.event.Event(
                pygame.MOUSEMOTION,
                rel=(10, 0),
                buttons=(0, 0, 1),
            ),
        )
        self.assertEqual(scene_viewer.orbital_camera.azimuth, 0.0)
        self.assertLess(scene_viewer.orbital_camera.target[0], 0.0)

    def test_escape_closes(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        self.assertFalse(scene_viewer.is_open)

    def test_drag_counts_the_pixels_of_the_window(
        self,
    ) -> None:
        azimuths: list[float] = []
        for window_size, drag_length in [((64, 48), 10), ((640, 480), 100)]:
            scene_viewer = make_scene_viewer()
            scene_viewer.window_size = window_size
            scene_viewer.handle_event(
                pygame.event.Event(
                    pygame.MOUSEMOTION,
                    rel=(drag_length, 0),
                    buttons=(1, 0, 0),
                ),
            )
            azimuths.append(scene_viewer.orbital_camera.azimuth)
        self.assertAlmostEqual(azimuths[0], azimuths[1])

    def test_arrow_keys_move_the_view(
        self,
    ) -> None:
        ## at zero azimuth and elevation, x points right and z points up
        for arrow_key, axis_index, sign in [
            (pygame.K_RIGHT, 0, 1.0),
            (pygame.K_LEFT, 0, -1.0),
            (pygame.K_UP, 2, 1.0),
            (pygame.K_DOWN, 2, -1.0),
        ]:
            with self.subTest(arrow_key=pygame.key.name(arrow_key)):
                scene_viewer = make_scene_viewer()
                scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=arrow_key))
                target = numpy.array(scene_viewer.orbital_camera.target)
                self.assertGreater(sign * target[axis_index], 0.0)
                numpy.testing.assert_allclose(numpy.delete(target, axis_index), 0.0, atol=1e-12)

    def test_held_arrow_key_keeps_moving_until_released(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        positions = [scene_viewer.orbital_camera.target[0]]
        for elapsed_seconds in (0.1, 0.2):
            scene_viewer.move_by_held_keys(elapsed_seconds)
            positions.append(scene_viewer.orbital_camera.target[0])
        self.assertAlmostEqual(positions[2] - positions[1], 2.0 * (positions[1] - positions[0]))
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_RIGHT))
        scene_viewer.move_by_held_keys(0.1)
        self.assertEqual(scene_viewer.orbital_camera.target[0], positions[2])

    def test_r_goes_back_to_the_first_view(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        start_orbital_camera = scene_viewer.orbital_camera
        scene_viewer.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        self.assertNotEqual(scene_viewer.orbital_camera, start_orbital_camera)
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        self.assertEqual(scene_viewer.orbital_camera, start_orbital_camera)

    def test_resizing_keeps_the_number_of_pixels(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        ## twice as large, but in the same shape
        scene_viewer.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                w=128,
                h=96,
            ),
        )
        self.assertEqual(scene_viewer.orbital_camera, make_scene_viewer().orbital_camera)
        scene_viewer.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                w=1200,
                h=400,
            ),
        )
        orbital_camera = scene_viewer.orbital_camera
        self.assertEqual((orbital_camera.num_pixels_x, orbital_camera.num_pixels_z), (96, 32))
        ## resetting the view does not undo the new shape
        scene_viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        self.assertEqual(scene_viewer.orbital_camera, orbital_camera)
        scene_viewer.level_index = len(PIXEL_DIVISORS) - 1
        picture = scene_viewer.compute_picture()
        assert picture is not None
        self.assertEqual(scene_viewer.add_picture(picture).shape, (32, 96, 3))

    def test_camera_info_follows_the_view(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.show_camera_info = True
        windows: list[NDArray[Any]] = []
        for _ in range(2):
            window = pygame.Surface((400, 300))
            scene_viewer._add_text_boxes(window)
            windows.append(pygame.surfarray.array3d(window))
            scene_viewer.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        ## pygame puts the horizontal axis first
        self.assertTrue(numpy.all(windows[0][0, 0] > 0))
        self.assertTrue(numpy.all(windows[0][-1] == 0))
        self.assertTrue(numpy.any(windows[0] != windows[1]))

    def test_performance_is_shown_above_the_view_once_measured(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scene_viewer.show_performance = True
        window = pygame.Surface((400, 300))
        scene_viewer._add_text_boxes(window)
        self.assertTrue(numpy.all(pygame.surfarray.array3d(window) == 0))
        scene_viewer.picture_times.add_picture(
            num_pixels_x=64,
            num_pixels_z=48,
            start_seconds=0.0,
            stop_seconds=0.1,
        )
        num_rows_filled: list[int] = []
        for show_camera_info in (False, True):
            scene_viewer.show_camera_info = show_camera_info
            window.fill((0, 0, 0))
            scene_viewer._add_text_boxes(window)
            ## pygame puts the horizontal axis first
            pixel_values = pygame.surfarray.array3d(window)
            self.assertTrue(numpy.all(pixel_values[0, 0] > 0))
            self.assertTrue(numpy.all(pixel_values[-1] == 0))
            num_rows_filled.append(int(numpy.count_nonzero(pixel_values[0, :, 0])))
        ## the view does not cover the speed
        self.assertGreater(num_rows_filled[1], num_rows_filled[0])

    def test_p_shows_and_hides_the_performance(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        p_event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p)
        for is_shown in (True, False):
            scene_viewer.handle_event(p_event)
            self.assertEqual(scene_viewer.show_performance, is_shown)
        ## the picture itself has not changed, so it is not computed again
        self.assertTrue(scene_viewer.must_finish_picture)
        self.assertEqual(scene_viewer.orbital_camera, scene_viewer.start_orbital_camera)

    def test_p_works_on_a_finished_picture(
        self,
    ) -> None:
        shown_states: list[bool] = []

        class WatchedSceneViewer(SceneViewer):

            def _add_text_boxes(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
                self,
                window: pygame.Surface,
            ) -> None:
                super()._add_text_boxes(window)
                shown_states.append(self.show_performance)
                if self.show_performance:
                    self.is_open: bool = False
                elif self.is_finished:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))

        scene_viewer = WatchedSceneViewer(GrayScene(), orbital_camera=make_scene_viewer().orbital_camera)
        with mock.patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            scene_viewer.run()
        self.assertEqual(shown_states, [False] * len(PIXEL_DIVISORS) + [True])

    def test_slow_scene_moves_with_coarse_pictures(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        scroll_event = pygame.event.Event(pygame.MOUSEWHEEL, y=1)
        scene_viewer.seconds_per_ray = 1e-9
        scene_viewer.handle_event(scroll_event)
        self.assertEqual(scene_viewer.level_index, len(PIXEL_DIVISORS) - 1)
        scene_viewer.seconds_per_ray = 1.0
        scene_viewer.handle_event(scroll_event)
        self.assertEqual(scene_viewer.level_index, 0)

    def test_slow_start_does_not_make_rays_look_slow(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        for _ in range(2):
            scene_viewer.scene = SlowToStartScene()
            scene_viewer.must_finish_picture = True
            picture = scene_viewer.compute_picture()
            assert picture is not None
            num_rays = picture.shape[0] * picture.shape[1]
            self.assertLess(scene_viewer.seconds_per_ray * num_rays, 0.5 * START_SECONDS)

    def test_first_picture_covers_every_pixel(
        self,
    ) -> None:
        scene_viewer = make_scene_viewer()
        picture = scene_viewer.compute_picture()
        assert picture is not None
        self.assertEqual(picture.shape, (48 // PIXEL_DIVISORS[0], 64 // PIXEL_DIVISORS[0], 3))
        numpy.testing.assert_allclose(picture, 0.5)

    def test_passes_are_averaged(
        self,
    ) -> None:
        scene_viewer = SceneViewer(
            GrayScene(),
            orbital_camera=make_scene_viewer().orbital_camera,
            num_passes=2,
        )
        scene_viewer.level_index = len(PIXEL_DIVISORS) - 1
        dark_picture = numpy.zeros((48, 64, 3))
        numpy.testing.assert_array_equal(scene_viewer.add_picture(dark_picture), 0.0)
        self.assertFalse(scene_viewer.is_finished)
        numpy.testing.assert_array_equal(scene_viewer.add_picture(dark_picture + 1.0), 0.5)
        self.assertTrue(scene_viewer.is_finished)
        ## moving starts the average again
        scene_viewer.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        self.assertFalse(scene_viewer.is_finished)
        numpy.testing.assert_array_equal(scene_viewer.summed_picture, 0.0)

    def test_new_scene_replaces_the_old_one(
        self,
    ) -> None:
        new_scene = GrayScene()
        waiting_scenes: list[GrayScene | None] = [None, new_scene]
        scene_viewer = SceneViewer(
            GrayScene(),
            orbital_camera=make_scene_viewer().orbital_camera,
            latest_scene_fn=waiting_scenes.pop,
        )
        scene_viewer.level_index = len(PIXEL_DIVISORS) - 1
        scene_viewer.add_picture(numpy.ones((48, 64, 3)))
        self.assertTrue(scene_viewer.is_finished)
        scene_viewer.update_scene()
        self.assertIs(scene_viewer.scene, new_scene)
        self.assertFalse(scene_viewer.is_finished)
        self.assertEqual(scene_viewer.level_index, len(PIXEL_DIVISORS) - 1)
        ## with nothing new, the finished picture stays
        scene_viewer.add_picture(numpy.ones((48, 64, 3)))
        scene_viewer.update_scene()
        self.assertTrue(scene_viewer.is_finished)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
