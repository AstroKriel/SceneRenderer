## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from enum import Enum
from pathlib import Path

## personal (remote)
from heimdall import validate_enums

## local
from hlidskjalf.scene_types import (
    DisplayFn,
    FloatArray,
    OrbitCamera,
    Scene,
)
from hlidskjalf.views import (
    camera_info,
    move_camera,
    render_pictures,
)

##
## === DATA TYPES
##


class Views(str, Enum):
    """Ways to look at a scene: one saved picture, a window to move around in, or a saved animation that goes around once."""

    SNAPSHOT = "snapshot"
    INTERACTIVE = "interactive"
    ORBIT = "orbit"


def resolve_view(
    view: str | Views,
) -> Views:
    """Resolve `view` (a `Views` member or its value, in any case) to a `Views` member."""
    return Views(
        validate_enums.as_valid_member(
            member=view,
            valid_enums=Views,
            param_name="view",
        ),
    )


##
## === VIEWS
##


def _render_finished_picture(
    *,
    scene: Scene,
    camera: OrbitCamera,
    num_passes: int,
    display_fn: DisplayFn | None,
    show_camera_info: bool,
) -> FloatArray:
    picture = render_pictures.render_picture(
        scene,
        camera=camera,
        num_passes=num_passes,
    )
    if display_fn is not None:
        picture = display_fn(picture)
    if show_camera_info:
        picture = camera_info.add_camera_info(
            picture,
            camera=camera,
        )
    return picture


def _explore_scene(
    *,
    scene: Scene,
    camera: OrbitCamera,
    title: str,
    num_passes: int,
    display_fn: DisplayFn | None,
    show_camera_info: bool,
    show_performance: bool,
) -> OrbitCamera:
    ## imported here, because the other views should work without `pygame`
    from hlidskjalf.views import view_scenes
    scene_viewer = view_scenes.SceneViewer(
        scene,
        camera=camera,
        num_passes=num_passes,
        display_fn=display_fn,
        show_camera_info=show_camera_info,
        show_performance=show_performance,
        title=title,
    )
    scene_viewer.run()
    return scene_viewer.camera


def show_scene(
    scene: Scene,
    *,
    camera: OrbitCamera,
    view: str | Views,
    output_dir: Path,
    scene_name: str,
    num_passes: int = 1,
    display_fn: DisplayFn | None = None,
    show_camera_info: bool = False,
    show_performance: bool = False,
    num_orbit_frames: int = 36,
    orbit_seconds: float = 4.8,
) -> OrbitCamera:
    """
    Show the scene in the chosen way, and return the camera as it was left: where the window closed, or else `camera`.

    Parameters
    ---
    - `view`:
        A `Views` member or its value; see `Views` for the options.

    - `output_dir`:
        Where a snapshot is saved as `<scene_name>.png`, and an orbit as `<scene_name>_orbit.gif`; the window saves nothing.

    - `scene_name`:
        Also the title of the window.

    - `show_camera_info`:
        Write the view in the top left corner; in the window, it follows the mouse.

    - `show_performance`:
        Write how quickly pictures are drawn in the top right corner of the window; the other views ignore it.

    - `num_orbit_frames`, `orbit_seconds`:
        Only used by an orbit, which starts at the azimuth of `camera`.
    """
    resolved_view = resolve_view(view)
    if resolved_view is Views.SNAPSHOT:
        render_pictures.save_picture(
            _render_finished_picture(
                scene=scene,
                camera=camera,
                num_passes=num_passes,
                display_fn=display_fn,
                show_camera_info=show_camera_info,
            ),
            file_path=output_dir / f"{scene_name}.png",
        )
        return camera
    elif resolved_view is Views.INTERACTIVE:
        return _explore_scene(
            scene=scene,
            camera=camera,
            title=scene_name,
            num_passes=num_passes,
            display_fn=display_fn,
            show_camera_info=show_camera_info,
            show_performance=show_performance,
        )
    elif resolved_view is Views.ORBIT:
        orbit_cameras = move_camera.create_orbit_cameras(
            camera,
            num_frames=num_orbit_frames,
        )
        render_pictures.save_animation(
            (
                _render_finished_picture(
                    scene=scene,
                    camera=_camera,
                    num_passes=num_passes,
                    display_fn=display_fn,
                    show_camera_info=show_camera_info,
                ) for _camera in orbit_cameras
            ),
            file_path=output_dir / f"{scene_name}_orbit.gif",
            num_seconds=orbit_seconds,
        )
        return camera
    else:
        raise ValueError(f"nothing is wired up for the `{resolved_view.value}` view.")


## } MODULE
