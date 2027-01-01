## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import os
import time

from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

## third-party
import numpy

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import (
    DisplayFn,
    FloatArray,
    OrbitalCamera,
    Scene,
)
from hlidskjalf.views import (
    camera_info,
    draw_text_boxes,
    move_camera,
    place_window,
)
from hlidskjalf.views.draw_text_boxes import DEFAULT_TEXT_BOX_STYLE, TextBoxStyle
from hlidskjalf.views.measure_pictures import PictureTimes
from hlidskjalf.views.place_window import DEFAULT_WINDOW_PLACEMENT, WindowPlacement
from hlidskjalf.views.save_performance import PerformanceFile, PerformanceValue

## pygame prints a greeting when it is imported, unless this is set first
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import pygame
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "opening a window needs `pygame`, which is optional; depend on `hlidskjalf[interactive]` to install it.",
    ) from error

##
## === TYPE ALIASES
##

## returns the scene to show from now on, or `None` if it has not changed
LatestSceneFn: TypeAlias = Callable[[], Scene | None]

##
## === GLOBAL PARAMS
##

## each picture has twice as many pixels along each side as the one before
PIXEL_DIVISORS: tuple[int, ...] = (16, 8, 4, 2, 1)
## a picture drawn while moving should take no longer than this
MAX_MOVING_SECONDS: float = 0.05
## rays are followed in batches this long, so that the mouse is never ignored for longer
MAX_BATCH_SECONDS: float = 0.03
MIN_BATCH_RAYS: int = 1024
IDLE_MILLISECONDS: int = 10
## which way each arrow key moves the view: right and up
DIRECTIONS_BY_KEY: dict[int, tuple[int, int]] = {
    pygame.K_LEFT: (-1, 0),
    pygame.K_RIGHT: (1, 0),
    pygame.K_UP: (0, 1),
    pygame.K_DOWN: (0, -1),
}
## in heights of the window: how far a tap on an arrow key moves the view, and how far each second of holding it does
HEIGHTS_PER_TAP: float = 0.03
HEIGHTS_PER_SECOND: float = 0.6
## one slow picture should not make the view jump
MAX_HELD_SECONDS: float = 0.25

##
## === SCENE VIEWER
##


class SceneViewer:
    """
    A window that shows a scene: drag to rotate, drag with the right button or use the arrow keys to pan, scroll to zoom, press R to go back to the first view, press P to show or hide the performance, and press escape or close the window to stop.

    Rotating turns the view around the vertical axis through the camera's target, which is always in the middle of the window; panning moves the target along.

    `window_placement` says how large the window is when it opens, and where; a desktop that places windows itself may ignore where. The camera sets how many pixels are drawn, and the picture is stretched to fill the window. Resizing the window changes the shape of the picture, but not how many pixels it has, so a larger window is as quick to draw.

    Each move draws the finest picture that is quick enough to keep up. When the mouse rests, finer pictures replace it, until every pixel of the camera has its own ray. Then `num_passes` full pictures are averaged, which smooths edges and noise. `display_fn` is applied after averaging, because averaging must be done on light, not on the colours of a screen.

    The performance is the speed of the most recent pictures, written in a corner; `show_performance` says whether it is shown from the start. A subclass can add its own lines in `describe_performance`. With `show_camera_info`, the view is written next to it, and follows the mouse. `text_box_style` sets the corner, the size of the text, and the colours of both.

    With `performance_file_path`, the speed is also saved to that `.csv` file, about once per second while pictures are drawn; a subclass can add its own columns in `measure_performance`.

    For a scene that changes with time, `latest_scene_fn` is asked for the latest one before each picture. It should return at once, because the window waits for it.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        orbital_camera: OrbitalCamera,
        num_passes: int = 1,
        display_fn: DisplayFn | None = None,
        latest_scene_fn: LatestSceneFn | None = None,
        show_camera_info: bool = False,
        show_performance: bool = False,
        performance_file_path: Path | None = None,
        text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
        window_placement: WindowPlacement = DEFAULT_WINDOW_PLACEMENT,
        title: str = "hlidskjalf",
    ) -> None:
        validate_types.ensure_finite_int(
            param=num_passes,
            param_name="num_passes",
            require_positive=True,
            allow_zero=False,
        )
        self.scene: Scene = scene
        self.orbital_camera: OrbitalCamera = orbital_camera
        self.start_orbital_camera: OrbitalCamera = orbital_camera
        self.window_size: tuple[int, int] = (orbital_camera.num_pixels_x, orbital_camera.num_pixels_z)
        self.held_arrow_keys: set[int] = set()
        self.num_passes: int = num_passes
        self.display_fn: DisplayFn | None = display_fn
        self.latest_scene_fn: LatestSceneFn | None = latest_scene_fn
        self.show_camera_info: bool = show_camera_info
        self.show_performance: bool = show_performance
        self.performance_file: PerformanceFile | None = None
        if performance_file_path is not None:
            self.performance_file = PerformanceFile(performance_file_path)
        self.picture_times: PictureTimes = PictureTimes()
        self.text_box_style: TextBoxStyle = text_box_style
        self.window_placement: WindowPlacement = window_placement
        self.title: str = title
        self.is_open: bool = True
        self.seconds_per_ray: float = 1e-6
        self._prepared_scene: Scene | None = None
        self._shown_picture: FloatArray | None = None
        self._text_has_changed: bool = False
        self.level_index: int = 0
        self.must_finish_picture: bool = True
        self.num_averaged: int = 0
        self.summed_picture: FloatArray = numpy.zeros(
            (orbital_camera.num_pixels_z, orbital_camera.num_pixels_x, 3),
        )

    @property
    def is_finished(
        self,
    ) -> bool:
        """`True` iff the picture on screen is the average of all passes."""
        return self.num_averaged >= self.num_passes

    def _choose_moving_level(
        self,
    ) -> int:
        """Choose the finest picture that is expected to be quick enough to draw while moving."""
        num_pixels = self.orbital_camera.num_pixels_x * self.orbital_camera.num_pixels_z
        for level_index in reversed(range(len(PIXEL_DIVISORS))):
            num_rays = num_pixels / PIXEL_DIVISORS[level_index]**2
            expected_seconds = num_rays * self.seconds_per_ray
            if expected_seconds <= MAX_MOVING_SECONDS:
                return level_index
        return 0

    def _move_to(
        self,
        orbital_camera: OrbitalCamera,
    ) -> None:
        self.orbital_camera = orbital_camera
        self.level_index = self._choose_moving_level()
        self.must_finish_picture = True
        picture_shape = (orbital_camera.num_pixels_z, orbital_camera.num_pixels_x, 3)
        if self.summed_picture.shape != picture_shape:
            self.summed_picture = numpy.zeros(picture_shape)
        self._restart_average()

    def _restart_average(
        self,
    ) -> None:
        self.num_averaged = 0
        self.summed_picture[:] = 0.0

    def update_scene(
        self,
    ) -> None:
        """Switch to the latest scene, if there is a new one; the view and the fineness of the picture stay as they are."""
        if self.latest_scene_fn is None:
            return
        scene = self.latest_scene_fn()
        if scene is not None:
            self.scene = scene
            self._restart_average()

    def _handle_mouse_motion(
        self,
        event: pygame.event.Event,
    ) -> None:
        """Rotate or pan the camera while a button is held; otherwise, moving the mouse does nothing."""
        left_button_is_held, _, right_button_is_held = event.buttons
        _, window_height = self.window_size
        drag_right = event.rel[0] / window_height
        drag_down = event.rel[1] / window_height
        if left_button_is_held:
            self._move_to(
                move_camera.rotate_camera(
                    self.orbital_camera,
                    drag_right=drag_right,
                    drag_down=drag_down,
                ),
            )
        elif right_button_is_held:
            self._move_to(
                move_camera.pan_camera(
                    self.orbital_camera,
                    drag_right=drag_right,
                    drag_down=drag_down,
                ),
            )

    def _pan_by_keys(
        self,
        *,
        arrow_keys: set[int],
        num_heights: float,
    ) -> None:
        """Move the view in the direction of the arrow keys; opposite ones cancel out."""
        num_right = sum(DIRECTIONS_BY_KEY[_arrow_key][0] for _arrow_key in arrow_keys)
        num_up = sum(DIRECTIONS_BY_KEY[_arrow_key][1] for _arrow_key in arrow_keys)
        if num_right == 0 and num_up == 0:
            return
        ## the view moves against the scene, which is what a drag moves
        self._move_to(
            move_camera.pan_camera(
                self.orbital_camera,
                drag_right=-num_right * num_heights,
                drag_down=num_up * num_heights,
            ),
        )

    def move_by_held_keys(
        self,
        elapsed_seconds: float,
    ) -> None:
        """Keep moving the view while arrow keys are held, equally fast however long each picture takes."""
        self._pan_by_keys(
            arrow_keys=self.held_arrow_keys,
            num_heights=HEIGHTS_PER_SECOND * min(elapsed_seconds, MAX_HELD_SECONDS),
        )

    def _resize_window(
        self,
        window_size: tuple[int, int],
    ) -> None:
        self.window_size = window_size
        self._move_to(
            move_camera.reshape_camera(
                self.orbital_camera,
                window_size=window_size,
                num_pixels=self.start_orbital_camera.num_pixels_x * self.start_orbital_camera.num_pixels_z,
            ),
        )

    def _reset_view(
        self,
    ) -> None:
        """Go back to the first view, in the shape that the window has now."""
        self._move_to(
            dataclasses.replace(
                self.start_orbital_camera,
                num_pixels_x=self.orbital_camera.num_pixels_x,
                num_pixels_z=self.orbital_camera.num_pixels_z,
            ),
        )

    def handle_event(
        self,
        event: pygame.event.Event,
    ) -> None:
        """Update the camera, or close the window, in response to one event of the mouse, the keyboard, or the window."""
        if event.type == pygame.QUIT:
            self.is_open = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.is_open = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            self._reset_view()
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
            self.show_performance = not self.show_performance
            self._text_has_changed = True
        elif event.type == pygame.KEYDOWN and event.key in DIRECTIONS_BY_KEY:
            ## move at once, so that a tap shorter than a picture is not missed
            self.held_arrow_keys.add(event.key)
            self._pan_by_keys(
                arrow_keys={event.key},
                num_heights=HEIGHTS_PER_TAP,
            )
        elif event.type == pygame.KEYUP:
            self.held_arrow_keys.discard(event.key)
        elif event.type == pygame.VIDEORESIZE:
            self._resize_window((max(event.w, 1), max(event.h, 1)))
        elif event.type == pygame.MOUSEMOTION:
            self._handle_mouse_motion(event)
        elif event.type == pygame.MOUSEWHEEL:
            self._move_to(move_camera.zoom_camera(self.orbital_camera, num_notches=event.y))

    def _handle_waiting_events(
        self,
    ) -> None:
        for event in pygame.event.get():
            self.handle_event(event)

    def _prepare_scene(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> None:
        """
        Follow one ray through a scene that has not been drawn before, so that `seconds_per_ray` only measures rays.

        A scene may work something out once, such as how much light reaches each cell, and then the first ray waits for it. Spread over the few rays of a coarse picture, that would make every ray look slow, and the next picture would be coarse for no reason.
        """
        if self.scene is self._prepared_scene:
            return
        self.scene.compute_ray_colors(
            ray_origin=ray_origin,
            ray_directions=ray_directions[:1],
        )
        self._prepared_scene = self.scene

    def compute_picture(
        self,
    ) -> FloatArray | None:
        """
        Compute the next picture; return `None` if the camera moves or the window closes before it is done.

        The first picture after a move is always finished, so that something is drawn during a long drag.
        """
        start_orbital_camera = self.orbital_camera
        orbital_camera = move_camera.coarsen_camera(
            start_orbital_camera,
            pixel_divisor=PIXEL_DIVISORS[self.level_index],
        )
        ray_origin = create_camera_rays.compute_camera_position(orbital_camera)
        ray_directions = create_camera_rays.create_camera_rays(
            orbital_camera,
            pixel_shift=create_camera_rays.compute_pixel_shift(self.num_averaged),
        )
        self._prepare_scene(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )
        num_rays = ray_directions.shape[0]
        ray_colors = numpy.zeros((num_rays, 3))
        start_index = 0
        elapsed_seconds = 0.0
        while start_index < num_rays:
            num_batch_rays = max(int(MAX_BATCH_SECONDS / self.seconds_per_ray), MIN_BATCH_RAYS)
            stop_index = min(start_index + num_batch_rays, num_rays)
            start_seconds = time.perf_counter()
            ray_colors[start_index:stop_index] = self.scene.compute_ray_colors(
                ray_origin=ray_origin,
                ray_directions=ray_directions[start_index:stop_index],
            )
            elapsed_seconds += time.perf_counter() - start_seconds
            ## averaging over the picture smooths out batches that only cross empty space
            self.seconds_per_ray = elapsed_seconds / stop_index
            start_index = stop_index
            if not self.must_finish_picture:
                self._handle_waiting_events()
                if self.orbital_camera is not start_orbital_camera or not self.is_open:
                    return None
        self.must_finish_picture = False
        return ray_colors.reshape(orbital_camera.num_pixels_z, orbital_camera.num_pixels_x, 3)

    def add_picture(
        self,
        picture: FloatArray,
    ) -> FloatArray:
        """Record that a picture is done, and return what to show: the picture itself, or the average of the full ones so far."""
        picture_is_coarse = self.level_index < len(PIXEL_DIVISORS) - 1
        if picture_is_coarse:
            self.level_index += 1
            return picture
        else:
            self.summed_picture += picture
            self.num_averaged += 1
            return self.summed_picture / self.num_averaged

    def describe_performance(
        self,
    ) -> dict[str, str]:
        """Write what key P shows, by name; nothing is shown while it is empty."""
        return self.picture_times.describe()

    def measure_performance(
        self,
    ) -> dict[str, PerformanceValue]:
        """Give one row of the performance file, by column name; the names must always be the same."""
        return self.picture_times.measure()

    def _add_text_boxes(
        self,
        window: pygame.Surface,
    ) -> None:
        """Write what was asked for in one corner, with the performance at the edge and the view next to it."""
        values_by_box: list[dict[str, str]] = []
        if self.show_performance:
            values_by_box.append(self.describe_performance())
        if self.show_camera_info:
            values_by_box.append(camera_info.format_camera(self.orbital_camera))
        num_rows_taken = 0
        for values in values_by_box:
            num_values = len(values)
            if num_values == 0:
                continue
            text_box = draw_text_boxes.draw_text_box(
                values,
                num_pixels_x=window.get_width(),
                num_pixels_z=window.get_height(),
                text_box_style=self.text_box_style,
            )
            num_rows, num_cols, _ = text_box.shape
            window.blit(
                pygame.image.frombuffer(text_box.tobytes(), (num_cols, num_rows), "RGBA"),
                draw_text_boxes.compute_box_position(
                    text_box,
                    num_pixels_x=window.get_width(),
                    num_pixels_z=window.get_height(),
                    corner=self.text_box_style.corner,
                    num_rows_taken=num_rows_taken,
                ),
            )
            num_rows_taken += num_rows

    def _show_picture(
        self,
        *,
        window: pygame.Surface,
        picture: FloatArray,
    ) -> None:
        self._shown_picture = picture
        self._text_has_changed = False
        if self.display_fn is not None:
            picture = self.display_fn(picture)
        pixel_values = (255.0 * numpy.clip(picture, 0.0, 1.0)).astype(numpy.uint8)
        ## pygame puts the horizontal axis first
        surface = pygame.surfarray.make_surface(pixel_values.swapaxes(0, 1))
        pygame.transform.smoothscale(surface, window.get_size(), window)
        ## added after scaling, so that the text stays sharp while the picture is coarse
        self._add_text_boxes(window)
        pygame.display.flip()

    def run(
        self,
    ) -> None:
        """Open the window, and keep it up to date until it is closed."""
        ## only the display is needed; `pygame.init` would also open the sound card
        pygame.display.init()
        try:
            screen_size = pygame.display.get_desktop_sizes()[0]
            self.window_size = place_window.compute_window_size(
                self.window_placement,
                orbital_camera=self.orbital_camera,
                screen_size=screen_size,
            )
            ## pygame keeps this surface as large as the window
            window = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
            pygame.display.set_window_position(
                place_window.compute_window_position(
                    self.window_placement,
                    window_size=self.window_size,
                    screen_size=screen_size,
                ),
            )
            pygame.display.set_caption(self.title)
            ## the first call compiles the loops, so it would make the rays look slow
            self.scene.compute_ray_colors(
                ray_origin=create_camera_rays.compute_camera_position(self.orbital_camera),
                ray_directions=create_camera_rays.create_camera_rays(self.orbital_camera)[:1],
            )
            start_seconds = time.perf_counter()
            open_seconds = start_seconds
            while self.is_open:
                self._handle_waiting_events()
                elapsed_seconds = time.perf_counter() - start_seconds
                start_seconds += elapsed_seconds
                self.move_by_held_keys(elapsed_seconds)
                self.update_scene()
                if self.is_finished:
                    ## no new picture is coming that would bring the text along
                    if self._text_has_changed and self._shown_picture is not None:
                        self._show_picture(
                            window=window,
                            picture=self._shown_picture,
                        )
                    pygame.time.wait(IDLE_MILLISECONDS)
                    continue
                picture = self.compute_picture()
                if picture is not None:
                    self._show_picture(
                        window=window,
                        picture=self.add_picture(picture),
                    )
                    self.picture_times.add_picture(
                        num_pixels_x=picture.shape[1],
                        num_pixels_z=picture.shape[0],
                        start_seconds=start_seconds,
                        stop_seconds=time.perf_counter(),
                    )
                    if self.performance_file is not None:
                        self.performance_file.add_row(
                            self.measure_performance(),
                            elapsed_seconds=time.perf_counter() - open_seconds,
                        )
        finally:
            pygame.display.quit()


## } MODULE
