## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import time

## third-party
import numpy
import pygame

## local
from hlidskjalf import create_camera_rays, move_camera
from hlidskjalf.scene_types import FloatArray, OrbitCamera, Scene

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

##
## === SCENE VIEWER
##


class SceneViewer:
    """
    A window that shows a scene: drag to rotate, scroll to zoom, and press escape or close the window to stop.

    Each move draws the finest picture that is quick enough to keep up. When the mouse rests, finer pictures replace it, until there is one ray per pixel.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        camera: OrbitCamera,
        title: str = "hlidskjalf",
    ) -> None:
        self.scene: Scene = scene
        self.camera: OrbitCamera = camera
        self.title: str = title
        self.is_open: bool = True
        self.seconds_per_ray: float = 1e-6
        self.level_index: int = 0
        self.must_finish_picture: bool = True

    @property
    def is_finished(
        self,
    ) -> bool:
        """`True` iff the picture on screen has one ray per pixel."""
        return self.level_index >= len(PIXEL_DIVISORS)

    def _choose_moving_level(
        self,
    ) -> int:
        """Choose the finest picture that is expected to be quick enough to draw while moving."""
        num_pixels = self.camera.num_pixels_x * self.camera.num_pixels_z
        for level_index in reversed(range(len(PIXEL_DIVISORS))):
            num_rays = num_pixels / PIXEL_DIVISORS[level_index]**2
            if num_rays * self.seconds_per_ray <= MAX_MOVING_SECONDS:
                return level_index
        return 0

    def _move_to(
        self,
        camera: OrbitCamera,
    ) -> None:
        self.camera = camera
        self.level_index = self._choose_moving_level()
        self.must_finish_picture = True

    def handle_event(
        self,
        event: pygame.event.Event,
    ) -> None:
        """Update the camera, or close the window, in response to one mouse or keyboard event."""
        if event.type == pygame.QUIT:
            self.is_open = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.is_open = False
        elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
            self._move_to(
                move_camera.rotate_camera(
                    self.camera,
                    drag_right=event.rel[0] / self.camera.num_pixels_z,
                    drag_down=event.rel[1] / self.camera.num_pixels_z,
                ),
            )
        elif event.type == pygame.MOUSEWHEEL:
            self._move_to(
                move_camera.zoom_camera(
                    self.camera,
                    num_notches=event.y,
                ),
            )

    def _handle_waiting_events(
        self,
    ) -> None:
        for event in pygame.event.get():
            self.handle_event(event)

    def compute_picture(
        self,
    ) -> FloatArray | None:
        """
        Compute the next picture; return `None` if the camera moves or the window closes before it is done.

        The first picture after a move is always finished, so that something is drawn during a long drag.
        """
        start_camera = self.camera
        camera = move_camera.coarsen_camera(
            start_camera,
            pixel_divisor=PIXEL_DIVISORS[self.level_index],
        )
        ray_origin = create_camera_rays.compute_camera_position(camera)
        ray_directions = create_camera_rays.create_camera_rays(camera)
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
                if self.camera is not start_camera or not self.is_open:
                    return None
        self.must_finish_picture = False
        return ray_colors.reshape(camera.num_pixels_z, camera.num_pixels_x, 3)

    def _show_picture(
        self,
        *,
        window: pygame.Surface,
        picture: FloatArray,
    ) -> None:
        pixel_values = (255.0 * numpy.clip(picture, 0.0, 1.0)).astype(numpy.uint8)
        ## pygame puts the horizontal axis first
        surface = pygame.surfarray.make_surface(
            pixel_values.swapaxes(
                0,
                1,
            ),
        )
        pygame.transform.smoothscale(surface, window.get_size(), window)
        pygame.display.flip()

    def run(
        self,
    ) -> None:
        """Open the window, and keep it up to date until it is closed."""
        ## only the display is needed; `pygame.init` would also open the sound card
        pygame.display.init()
        try:
            window = pygame.display.set_mode((self.camera.num_pixels_x, self.camera.num_pixels_z))
            pygame.display.set_caption(self.title)
            ## the first call compiles the loops, so it would make the rays look slow
            self.scene.compute_ray_colors(
                ray_origin=create_camera_rays.compute_camera_position(self.camera),
                ray_directions=create_camera_rays.create_camera_rays(self.camera)[:1],
            )
            while self.is_open:
                self._handle_waiting_events()
                if self.is_finished:
                    pygame.time.wait(IDLE_MILLISECONDS)
                    continue
                picture = self.compute_picture()
                if picture is not None:
                    self._show_picture(
                        window=window,
                        picture=picture,
                    )
                    self.level_index += 1
        finally:
            pygame.display.quit()


## } MODULE
