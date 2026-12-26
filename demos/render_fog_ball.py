## { SCRIPT
"""
Render a uniform ball of fog beside one that thins towards its edge, against a bright background.

Run it with `uv run demos/render_fog_ball.py`; the picture is saved to `figures/fog_balls.png`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## personal
from huginn import manage_log

## local
from hlidskjalf import compute_intersections, compute_transmittance, create_camera_rays
from hlidskjalf.scene_types import (
    Ball,
    ExtinctionFn,
    FloatArray,
    OrbitCamera,
)

##
## === GLOBAL PARAMS
##

BALL: Ball = Ball(
    center=(0.0, 0.0, 0.0),
    radius=2.0,
)
CAMERA: OrbitCamera = OrbitCamera(
    target=BALL.center,
    distance=5.0,
    azimuth=0.0,
    elevation=0.0,
    field_of_view=1.0,
    num_pixels_x=600,
    num_pixels_z=450,
)
NUM_STEPS: int = 64
FIGURE_PATH: Path = Path(__file__).parent.parent / "figures" / "fog_balls.png"

##
## === FOG
##


def compute_uniform_extinction(
    positions: FloatArray,
) -> FloatArray:
    return numpy.full(positions.shape[0], 0.75, dtype=numpy.float64)


def compute_soft_extinction(
    positions: FloatArray,
) -> FloatArray:
    radii_squared: FloatArray = numpy.sum((positions - numpy.array(BALL.center))**2, axis=1)
    return 1.5 * (1.0 - radii_squared / BALL.radius**2)


##
## === PICTURE
##


def render_fog_ball(
    extinction_fn: ExtinctionFn,
) -> FloatArray:
    """Render the light that reaches each pixel; 1 is the full brightness of the background."""
    ray_origin = create_camera_rays.compute_camera_position(CAMERA)
    ray_directions = create_camera_rays.create_camera_rays(CAMERA)
    enter_distances, exit_distances = compute_intersections.compute_ball_interval(
        ray_origin=ray_origin,
        ray_directions=ray_directions,
        ball=BALL,
    )
    optical_depth = compute_transmittance.compute_optical_depth(
        ray_origin=ray_origin,
        ray_directions=ray_directions,
        enter_distances=enter_distances,
        exit_distances=exit_distances,
        extinction_fn=extinction_fn,
        num_steps=NUM_STEPS,
    )
    transmittance = compute_transmittance.compute_transmittance(optical_depth)
    return transmittance.reshape(CAMERA.num_pixels_z, CAMERA.num_pixels_x)


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("rendering two balls of fog")
    fig, axs = mpl_plot.subplots(
        ncols=2,
        figsize=(10, 4),
    )
    extinction_fns = {
        "uniform fog": compute_uniform_extinction,
        "fog that thins towards the edge": compute_soft_extinction,
    }
    for ax, (title, extinction_fn) in zip(axs, extinction_fns.items(), strict=True):
        ax.imshow(
            render_fog_ball(extinction_fn),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(title)
        ax.axis("off")
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=200)
    mpl_plot.close(fig)
    manage_log.log_outcome(
        f"saved {FIGURE_PATH}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
