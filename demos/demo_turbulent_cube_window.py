## { SCRIPT
"""
Open a window on a cube of made-up turbulence; drag to rotate it and scroll to zoom.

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

## local
from hlidskjalf import view_scenes, volume_scene
from hlidskjalf.scene_types import Box, FloatArray, OrbitCamera

##
## === GLOBAL PARAMS
##

NUM_CELLS: int = 128
## the power in each mode of a turbulent field falls as k^(-11/3)
AMPLITUDE_EXPONENT: float = -11.0 / 6.0
LOG_DENSITY_SCATTER: float = 1.2
MAX_EXTINCTION: float = 25.0

##
## === MADE-UP TURBULENCE
##


def generate_turbulent_density(
    *,
    num_cells: int,
    seed: int,
) -> FloatArray:
    """Generate a lognormal density with the spectrum of turbulence; its median is 1."""
    random_generator = numpy.random.default_rng(seed)
    modes_full = num_cells * numpy.fft.fftfreq(num_cells)
    modes_half = num_cells * numpy.fft.rfftfreq(num_cells)
    k_magn = numpy.sqrt(
        modes_full[:, numpy.newaxis, numpy.newaxis]**2 + modes_full[numpy.newaxis, :, numpy.newaxis]**2 +
        modes_half[numpy.newaxis, numpy.newaxis, :]**2,
    )
    ## the mean has no direction to vary in, so it is left out
    k_magn[0, 0, 0] = numpy.inf
    white_noise = random_generator.normal(size=(num_cells, num_cells, num_cells))
    log_density = numpy.fft.irfftn(
        numpy.fft.rfftn(white_noise) * k_magn**AMPLITUDE_EXPONENT,
        s=white_noise.shape,
        axes=(0, 1, 2),
    )
    return numpy.exp(LOG_DENSITY_SCATTER * log_density / numpy.std(log_density))


def make_turbulent_scene() -> volume_scene.VolumeScene:
    log_density = numpy.log(
        generate_turbulent_density(
            num_cells=NUM_CELLS,
            seed=1,
        ),
    )
    table_positions = numpy.linspace(0.0, 1.0, 256)
    return volume_scene.VolumeScene(
        values=log_density,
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
    manage_log.log_task("opening a cube of made-up turbulence; press escape to stop")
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
