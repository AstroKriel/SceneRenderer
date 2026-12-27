## { SCRIPT
"""
Save two pictures of the same cube of synthetic turbulence: on black, where only the dense gas shows, and on white, where the thin gas shows too.

Run it with `uv run demos/demo_turbulent_cube.py`; the pictures are saved next to it. To make the ones in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
from pathlib import Path

## third-party
import cmasher  # noqa: F401  # pyright: ignore[reportUnusedImport]  # adds its colour maps to matplotlib
import matplotlib
import numpy

## personal
from huginn import manage_log

## local
from demo_turbulent_cube_window import MAX_EXTINCTION, make_turbulent_scene
from hlidskjalf import render_pictures
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.volume_scene import TransferTable, VolumeScene

##
## === GLOBAL PARAMS
##

## a larger picture, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 640 if SAVE_TO_GALLERY else 320
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.4,
    azimuth=0.6,
    elevation=0.4,
    field_of_view=0.7,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=3 * NUM_PIXELS_X // 4,
)

##
## === THE CUBE ON WHITE
##


def put_on_white(
    scene: VolumeScene,
) -> VolumeScene:
    """Show the densest gas in yellow and the thinnest in green, both opaque; gas near the median density is clear."""
    table_positions = numpy.linspace(-1.0, 1.0, 256)
    return dataclasses.replace(
        scene,
        transfer_table=TransferTable(
            ## the logarithm of the median density is zero, which is the middle of the colour map
            value_bounds=(-4.0, 4.0),
            colors=matplotlib.colormaps["cmr.wildfire"](0.5 + 0.5 * table_positions)[:, :3],
            extinctions=MAX_EXTINCTION * numpy.abs(table_positions)**3,
        ),
        backdrop=create_solid_backdrop((1.0, 1.0, 1.0)),
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    scene_on_black = make_turbulent_scene()
    scenes = {
        "black": scene_on_black,
        "white": put_on_white(scene_on_black),
    }
    for backdrop_name, scene in scenes.items():
        manage_log.log_task(f"rendering a cube of synthetic turbulence on {backdrop_name}")
        picture_path = OUTPUT_DIR / f"turbulent_cube-backdrop={backdrop_name}.png"
        render_pictures.save_picture(
            render_pictures.render_picture(
                scene,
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
