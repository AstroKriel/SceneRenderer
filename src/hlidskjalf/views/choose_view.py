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
    OrbitalCamera,
    Scene,
)
from hlidskjalf.views import (
    camera_info,
    move_camera,
    render_pictures,
)
from hlidskjalf.views.draw_text_boxes import DEFAULT_TEXT_BOX_STYLE, TextBoxStyle
from hlidskjalf.views.place_window import DEFAULT_WINDOW_PLACEMENT, WindowPlacement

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


def create_view_path(
    *,
    view: str | Views,
    output_dir: Path,
    scene_name: str,
) -> Path:
    """Name the file that `show_scene` saves a snapshot or an orbit in; the window saves nothing."""
    resolved_view = resolve_view(view)
    if resolved_view is Views.SNAPSHOT:
        return output_dir / f"{scene_name}.png"
    elif resolved_view is Views.ORBIT:
        return output_dir / f"{scene_name}_orbit.gif"
    else:
        raise ValueError(f"nothing is saved for the `{resolved_view.value}` view.")


##
## === VIEWS
##


def _render_finished_picture(
    *,
    scene: Scene,
    orbital_camera: OrbitalCamera,
    num_passes: int,
    display_fn: DisplayFn | None,
    show_camera_info: bool,
    text_box_style: TextBoxStyle,
) -> FloatArray:
    picture = render_pictures.render_picture(
        scene,
        orbital_camera=orbital_camera,
        num_passes=num_passes,
    )
    if display_fn is not None:
        picture = display_fn(picture)
    if show_camera_info:
        picture = camera_info.add_camera_info(
            picture,
            orbital_camera=orbital_camera,
            text_box_style=text_box_style,
        )
    return picture


def _explore_scene(
    *,
    scene: Scene,
    orbital_camera: OrbitalCamera,
    title: str,
    num_passes: int,
    display_fn: DisplayFn | None,
    show_camera_info: bool,
    text_box_style: TextBoxStyle,
    show_performance: bool,
    window_placement: WindowPlacement,
) -> OrbitalCamera:
    ## imported here, because the other views should work without `pygame`
    from hlidskjalf.views import view_scenes
    scene_viewer = view_scenes.SceneViewer(
        scene,
        orbital_camera=orbital_camera,
        num_passes=num_passes,
        display_fn=display_fn,
        show_camera_info=show_camera_info,
        text_box_style=text_box_style,
        show_performance=show_performance,
        window_placement=window_placement,
        title=title,
    )
    scene_viewer.run()
    return scene_viewer.orbital_camera


def show_scene(
    scene: Scene,
    *,
    orbital_camera: OrbitalCamera,
    view: str | Views,
    output_dir: Path,
    scene_name: str,
    num_passes: int = 1,
    display_fn: DisplayFn | None = None,
    show_camera_info: bool = False,
    show_performance: bool = False,
    text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
    window_placement: WindowPlacement = DEFAULT_WINDOW_PLACEMENT,
    num_orbit_frames: int = 36,
    orbit_seconds: float = 4.8,
) -> OrbitalCamera:
    """
    Show the scene in the chosen way, and return the camera as it was left: where the window closed, or else `orbital_camera`.

    Parameters
    ---
    - `view`:
        A `Views` member or its value; see `Views` for the options.

    - `output_dir`:
        Where a snapshot or an orbit is saved; see `create_view_path` for the name of the file.

    - `scene_name`:
        Also the title of the window.

    - `num_passes`:
        How many pictures to average, which smooths edges and noise.

    - `display_fn`:
        Maps colours to between 0 and 1, for a scene that can be brighter than 1; see `DisplayFn`.

    - `show_camera_info`:
        Write the view in a corner; in the window, it follows the mouse.

    - `show_performance`:
        Write how quickly pictures are drawn in a corner of the window, next to the view, from the start; key P shows or hides it. The other views ignore it.

    - `text_box_style`:
        Which corner the text is in, its size, and its colours.

    - `window_placement`:
        How large the window is when it opens, and where; the other views ignore it.

    - `num_orbit_frames`, `orbit_seconds`:
        Only used by an orbit, which starts at the azimuth of `orbital_camera`.
    """
    resolved_view = resolve_view(view)
    if resolved_view is Views.SNAPSHOT:
        render_pictures.save_picture(
            _render_finished_picture(
                scene=scene,
                orbital_camera=orbital_camera,
                num_passes=num_passes,
                display_fn=display_fn,
                show_camera_info=show_camera_info,
                text_box_style=text_box_style,
            ),
            file_path=create_view_path(
                view=resolved_view,
                output_dir=output_dir,
                scene_name=scene_name,
            ),
        )
        return orbital_camera
    elif resolved_view is Views.INTERACTIVE:
        return _explore_scene(
            scene=scene,
            orbital_camera=orbital_camera,
            title=scene_name,
            num_passes=num_passes,
            display_fn=display_fn,
            show_camera_info=show_camera_info,
            text_box_style=text_box_style,
            show_performance=show_performance,
            window_placement=window_placement,
        )
    elif resolved_view is Views.ORBIT:
        orbit_cameras = move_camera.create_orbit_cameras(orbital_camera, num_frames=num_orbit_frames)
        render_pictures.save_animation(
            (
                _render_finished_picture(
                    scene=scene,
                    orbital_camera=_orbital_camera,
                    num_passes=num_passes,
                    display_fn=display_fn,
                    show_camera_info=show_camera_info,
                    text_box_style=text_box_style,
                ) for _orbital_camera in orbit_cameras
            ),
            file_path=create_view_path(
                view=resolved_view,
                output_dir=output_dir,
                scene_name=scene_name,
            ),
            num_seconds=orbit_seconds,
        )
        return orbital_camera
    else:
        raise ValueError(f"nothing is wired up for the `{resolved_view.value}` view.")


## } MODULE
