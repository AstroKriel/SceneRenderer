## { SCRIPT
"""
Explore a cube of synthetic turbulence in a window, or save a picture of it.

Run it with `uv run demos/demo_turbulent_cube.py`. With `INTERACTIVE` on, it opens a window, and prints the view when the window closes. Paste that into `CAMERA`, and turn `INTERACTIVE` off to save a picture of the view next to this script. To make the picture in `gallery/`, set `SAVE_TO_GALLERY` too.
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
from hlidskjalf import render_pictures, volume_scene
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray, OrbitCamera
from hlidskjalf.wireframe import Wireframe

##
## === GLOBAL PARAMS
##

## `True` opens a window; `False` saves a picture
INTERACTIVE: bool = True
## a larger picture, for the gallery; only used when `INTERACTIVE` is `False`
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

NUM_CELLS: int = 128
## the energy at each wavenumber falls as in Kolmogorov's turbulence
SPECTRUM_EXPONENT: float = -5.0 / 3.0
## the largest structures are about this fraction of the box; smaller ones fill the box more evenly
LARGEST_STRUCTURE: float = 1.0 / 2.0
## the same seed always gives the same cube
SEED: int = 9
LOG_DENSITY_SCATTER: float = 1.2
MAX_EXTINCTION: float = 25.0

##
## === SYNTHETIC TURBULENCE
##


def generate_log_density() -> FloatArray:
    """Generate the logarithm of a lognormal density with the spectrum of turbulence; the median density is 1."""
    ## the number of waves that fit into the box along each axis
    wavenumbers = numpy.fft.fftfreq(NUM_CELLS, d=1.0 / NUM_CELLS)
    k_x, k_y, k_z = numpy.meshgrid(
        wavenumbers,
        wavenumbers,
        wavenumbers,
        indexing="ij",
    )
    k_magnitudes = numpy.sqrt(k_x**2 + k_y**2 + k_z**2)
    is_small_enough = k_magnitudes >= 1.0 / LARGEST_STRUCTURE
    ## a shell of radius k holds about k^2 waves, so each carries energy k^(exponent - 2), and its amplitude is the root
    amplitudes = numpy.zeros_like(k_magnitudes)
    amplitudes[is_small_enough] = k_magnitudes[is_small_enough]**(0.5 * (SPECTRUM_EXPONENT - 2.0))
    random_generator = numpy.random.RandomState(SEED)
    real_parts = random_generator.standard_normal(amplitudes.shape)
    imaginary_parts = random_generator.standard_normal(amplitudes.shape)
    log_density = numpy.fft.ifftn(amplitudes * (real_parts + 1j * imaginary_parts)).real
    return LOG_DENSITY_SCATTER * log_density / float(numpy.std(log_density))


def make_turbulent_scene() -> volume_scene.VolumeScene:
    """Make the cube on white, darker where it is denser, with lines along its edges."""
    table_positions = numpy.linspace(0.0, 1.0, 256)
    return volume_scene.VolumeScene(
        values=generate_log_density(),
        box=Box(
            lower_corner=(-0.5, -0.5, -0.5),
            upper_corner=(0.5, 0.5, 0.5),
        ),
        transfer_table=volume_scene.TransferTable(
            value_bounds=(-1.0, 4.0),
            colors=matplotlib.colormaps["cmr.ocean_r"](table_positions)[:, :3],
            ## a steep rise hides the thin gas, so the dense filaments can be seen
            extinctions=MAX_EXTINCTION * table_positions**3,
        ),
        backdrop=create_solid_backdrop((1.0, 1.0, 1.0)),
        wireframe=Wireframe(
            line_width=0.006,
            color=(0.0, 0.0, 0.0),
        ),
    )


##
## === EXPLORE OR SAVE
##


def print_view(
    camera: OrbitCamera,
) -> None:
    """Print the parts of the camera that the mouse changes, as they are written in `CAMERA`."""
    target_x, target_y, target_z = camera.target
    manage_log.log_note("to save this view, paste these lines into `CAMERA`, and set `INTERACTIVE` to `False`:")
    manage_log.log_return(
        f"    target=({target_x:.3f}, {target_y:.3f}, {target_z:.3f}),\n"
        f"    distance={camera.distance:.3f},\n"
        f"    azimuth={camera.azimuth:.3f},\n"
        f"    elevation={camera.elevation:.3f},",
    )


def explore_scene(
    scene: volume_scene.VolumeScene,
) -> None:
    ## imported here, because saving a picture should not need `pygame`
    from hlidskjalf import view_scenes
    manage_log.log_task("opening a cube of synthetic turbulence; press escape to stop")
    viewer = view_scenes.SceneViewer(
        scene,
        ## the same shape as the saved picture, so that both frame the cube alike
        camera=dataclasses.replace(
            CAMERA,
            num_pixels_x=750,
            num_pixels_z=700,
        ),
        title="turbulent cube",
    )
    viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )
    print_view(viewer.camera)


def save_scene(
    scene: volume_scene.VolumeScene,
) -> None:
    manage_log.log_task("rendering a cube of synthetic turbulence")
    picture_path = OUTPUT_DIR / "turbulent_cube.png"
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
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    scene = make_turbulent_scene()
    if INTERACTIVE:
        explore_scene(scene)
    else:
        save_scene(scene)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
