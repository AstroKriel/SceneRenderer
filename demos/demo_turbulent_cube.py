## { SCRIPT
"""
Save a picture of the cube of synthetic turbulence that `demo_turbulent_cube_window.py` opens.

Run it with `uv run demos/demo_turbulent_cube.py`; the picture is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from huginn import manage_log

## local
from demo_turbulent_cube_window import make_turbulent_scene
from hlidskjalf import render_pictures
from hlidskjalf.scene_types import OrbitCamera

##
## === GLOBAL PARAMS
##

## a larger picture, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 900 if SAVE_TO_GALLERY else 300
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.9,
    azimuth=0.6,
    elevation=0.4,
    field_of_view=0.66,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=14 * NUM_PIXELS_X // 15,
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("rendering a cube of synthetic turbulence")
    picture_path = OUTPUT_DIR / "turbulent_cube.png"
    render_pictures.save_picture(
        render_pictures.render_picture(
            make_turbulent_scene(),
            camera=CAMERA,
            num_passes=NUM_PASSES,
        ),
        file_path=picture_path,
    )
    manage_log.log_outcome(
        f"saved {picture_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
