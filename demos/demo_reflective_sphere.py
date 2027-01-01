## { SCRIPT
"""
Look at a ray traced reflective sphere in front of a backdrop: explore it in a window, save a picture of it, or save an animation that goes around it.

Run it with `uv run demos/demo_reflective_sphere.py`; `VIEW` chooses what it does. When the window closes, the script prints the view it was left at. Paste that into `ORBITAL_CAMERA` to save it as a snapshot or an orbit, next to this script. To make the picture in `gallery/`, choose the snapshot and set `SAVE_TO_GALLERY`. To try another shape, edit `compute_distance`; if it is larger, also widen `bounding_ball`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numba
import numpy

## personal
from huginn import manage_log

## local
from hlidskjalf.backdrop import Backdrop, BackdropNoise
from hlidskjalf.scene_types import Ball, OrbitalCamera
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.views import (
    camera_info,
    choose_view,
    window_controls,
)
from hlidskjalf.views.choose_view import Views

##
## === GLOBAL PARAMS
##

## a window to explore, one picture, or an animation; see `Views`
VIEW: Views = Views.INTERACTIVE
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False
## a larger, smoother version, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 900 if SAVE_TO_GALLERY else 750
NUM_PASSES: int = 16 if SAVE_TO_GALLERY else 8
ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=4.0,
    azimuth=0.0,
    elevation=0.2,
    field_of_view=0.7,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=14 * NUM_PIXELS_X // 15,
)
BACKDROP: Backdrop = Backdrop(
    zenith_color=(0.75, 0.88, 1.00),
    horizon_color=(0.10, 0.16, 0.30),
    backdrop_noise=BackdropNoise(
        width=0.3,
        strength=0.25,
        seed=1,
    ),
)

##
## === SCENE
##


@numba.njit
def compute_distance(
    x: float,
    y: float,
    z: float,
) -> float:
    """Compute the distance to a sphere of radius 1, negative inside; this is all that describes the shape."""
    return numpy.sqrt(x**2 + y**2 + z**2) - 1.0


SCENE: SurfaceScene = SurfaceScene(
    surfaces=[
        Surface(
            signed_distance_fn=compute_distance,
            bounding_ball=Ball(
                center=(0.0, 0.0, 0.0),
                radius=1.1,
            ),
            ## black, so that all of the light from the sphere is reflected
            material=Material(
                color=(0.0, 0.0, 0.0),
                reflected_fraction=0.85,
            ),
        ),
    ],
    backdrop=BACKDROP,
    ## stricter than usual, which keeps the rim of a mirror sharp
    hit_tolerance=1e-5,
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    if VIEW is Views.INTERACTIVE:
        manage_log.log_task("opening window: reflective sphere")
        manage_log.log_note("controls", items=window_controls.describe_controls())
        manage_log.log_note("window is black while the rendering code compiles")
    else:
        manage_log.log_task(f"rendering {VIEW.value}: reflective sphere")
    last_orbital_camera = choose_view.show_scene(
        SCENE,
        orbital_camera=ORBITAL_CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="reflective_sphere",
        num_passes=NUM_PASSES,
        show_camera_info=SHOW_CAMERA_INFO,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)
        manage_log.log_note("to save this view, change `VIEW` and paste these lines into `ORBITAL_CAMERA`")
        manage_log.log_return(camera_info.format_camera_lines(last_orbital_camera))
    else:
        manage_log.log_outcome(
            f"rendered {VIEW.value}: reflective sphere",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "file":
                choose_view.create_view_path(
                    view=VIEW,
                    output_dir=OUTPUT_DIR,
                    scene_name="reflective_sphere",
                ),
            },
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
