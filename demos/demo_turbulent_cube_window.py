## { SCRIPT
"""
Open a window on a cube of synthetic turbulence; drag to rotate it and scroll to zoom.

Run it with `uv run demos/demo_turbulent_cube_window.py`. The first picture takes a few seconds, while the loops compile.
"""

##
## === DEPENDENCIES
##

## third-party
import matplotlib
import numpy

## personal
from huginn import manage_log
from jormi.ww_arrays.uniform_grid.farrays_3d import filter_farrays, generate_farrays

## local
from hlidskjalf import view_scenes, volume_scene
from hlidskjalf.scene_types import Box, FloatArray, OrbitCamera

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
    resolution = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    ## `jormi` draws from the shared random generator of numpy
    numpy.random.seed(SEED)
    log_density = filter_farrays.compute_bandpass_filtered_sarray(
        sarray_3d=generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=resolution,
            spectrum_exponent=SPECTRUM_EXPONENT,
        ),
        resolution_3d=resolution,
        ## a wave with wavenumber k fits into the box k times
        k_min=1.0 / LARGEST_STRUCTURE,
        k_max=float(NUM_CELLS),  # beyond the smallest waves on the grid, so none of those are lost
    )
    return LOG_DENSITY_SCATTER * log_density / float(numpy.std(log_density))


def make_turbulent_scene() -> volume_scene.VolumeScene:
    table_positions = numpy.linspace(0.0, 1.0, 256)
    return volume_scene.VolumeScene(
        values=generate_log_density(),
        box=Box(
            lower_corner=(-0.5, -0.5, -0.5),
            upper_corner=(0.5, 0.5, 0.5),
        ),
        transfer_table=volume_scene.TransferTable(
            value_bounds=(-1.0, 4.0),
            colors=matplotlib.colormaps["inferno"](table_positions)[:, :3],
            ## a steep rise hides the thin gas, so the dense filaments can be seen
            extinctions=MAX_EXTINCTION * table_positions**3,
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
            distance=2.2,
            azimuth=0.6,
            elevation=0.4,
            field_of_view=0.8,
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
