## { SCRIPT
"""
Look at a cube of synthetic turbulence: explore it in a window, save a picture of it, or save an animation that goes around it.

Run it with `uv run demos/demo_turbulent_cube.py`; `VIEW` chooses what it does. When the window closes, the script prints the view it was left at. Paste that into `ORBITAL_CAMERA` to save it as a snapshot or an orbit, next to this script. To make the picture in `gallery/`, choose the snapshot and set `SAVE_TO_GALLERY`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import cmasher  # noqa: F401  # pyright: ignore[reportUnusedImport]  # adds its colour maps to matplotlib
import matplotlib
import numpy

## personal
from huginn import manage_log

## local
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import (
    Box,
    FloatArray,
    OrbitalCamera,
)
from hlidskjalf.scenes.volumes import volume_scene
from hlidskjalf.scenes.volumes.wireframe import Wireframe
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
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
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
    k_x, k_y, k_z = numpy.meshgrid(wavenumbers, wavenumbers, wavenumbers, indexing="ij")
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
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    if VIEW is Views.INTERACTIVE:
        manage_log.log_task("opening window: turbulent cube")
        manage_log.log_note("controls", items=window_controls.describe_controls())
        manage_log.log_note("window is black while the rendering code compiles")
    else:
        manage_log.log_task(f"rendering {VIEW.value}: turbulent cube")
    last_orbital_camera = choose_view.show_scene(
        make_turbulent_scene(),
        orbital_camera=ORBITAL_CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="turbulent_cube",
        num_passes=NUM_PASSES,
        show_camera_info=SHOW_CAMERA_INFO,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)
        manage_log.log_note("to save this view, change `VIEW` and paste these lines into `ORBITAL_CAMERA`")
        manage_log.log_return(camera_info.format_camera_lines(last_orbital_camera))
    else:
        manage_log.log_outcome(
            f"rendered {VIEW.value}: turbulent cube",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "file":
                choose_view.create_view_path(
                    view=VIEW,
                    output_dir=OUTPUT_DIR,
                    scene_name="turbulent_cube",
                ),
            },
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
