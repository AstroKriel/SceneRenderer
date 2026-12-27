## { SCRIPT
"""
Open a window on a cube of synthetic turbulence; drag to rotate it and scroll to zoom.

Run it with `uv run demos/demo_turbulent_cube_window.py`. The first picture takes a few seconds, while the loops compile.
"""

##
## === DEPENDENCIES
##

## third-party
import cmasher  # noqa: F401  # pyright: ignore[reportUnusedImport]  # adds its colour maps to matplotlib
import matplotlib
import numpy

## personal
from huginn import manage_log

## local
from hlidskjalf import view_scenes, volume_scene
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray, OrbitCamera
from hlidskjalf.wireframe import Wireframe

##
## === GLOBAL PARAMS
##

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
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("opening a cube of synthetic turbulence; press escape to stop")
    viewer = view_scenes.SceneViewer(
        make_turbulent_scene(),
        camera=OrbitCamera(
            target=(0.0, 0.0, 0.0),
            distance=2.9,
            azimuth=0.6,
            elevation=0.4,
            field_of_view=0.66,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        title="turbulent cube",
    )
    viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
