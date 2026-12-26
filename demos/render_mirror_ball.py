## { SCRIPT
"""
Render a mirror ball in front of three backdrops, each seen from four sides.

Run it with `uv run demos/render_mirror_ball.py`; the picture is saved to `figures/mirror_balls.png`.
"""

##
## === DEPENDENCIES
##

## stdlib
import math
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## personal
from huginn import manage_log

## local
from hlidskjalf import render_pictures
from hlidskjalf.backdrop import Backdrop, BackdropNoise, create_solid_backdrop
from hlidskjalf.mirror_ball import MirrorBallScene
from hlidskjalf.scene_types import Ball, OrbitCamera

##
## === GLOBAL PARAMS
##

BALL: Ball = Ball(
    center=(0.0, 0.0, 0.0),
    radius=1.0,
)
BACKDROPS: dict[str, Backdrop] = {
    "solid": create_solid_backdrop((0.35, 0.50, 0.60)),
    "gradient": Backdrop(
        zenith_color=(0.75, 0.88, 1.00),
        horizon_color=(0.10, 0.16, 0.30),
    ),
    "gradient and noise": Backdrop(
        zenith_color=(0.75, 0.88, 1.00),
        horizon_color=(0.10, 0.16, 0.30),
        noise=BackdropNoise(),
    ),
}
## how far the camera has moved around the ball, and how high it is, in degrees
VIEWS: tuple[tuple[float, float], ...] = ((0.0, 10.0), (45.0, 10.0), (90.0, 10.0), (0.0, 60.0))
NUM_PASSES: int = 8
FIGURE_PATH: Path = Path(__file__).parent.parent / "figures" / "mirror_balls.png"

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("rendering a mirror ball in front of three backdrops")
    fig, axs = mpl_plot.subplots(
        nrows=len(BACKDROPS),
        ncols=len(VIEWS),
        figsize=(3.0 * len(VIEWS), 3.0 * len(BACKDROPS)),
        layout="constrained",
    )
    for row_index, (backdrop_name, backdrop) in enumerate(BACKDROPS.items()):
        for column_index, (azimuth, elevation) in enumerate(VIEWS):
            picture = render_pictures.render_picture(
                MirrorBallScene(
                    ball=BALL,
                    backdrop=backdrop,
                ),
                camera=OrbitCamera(
                    target=BALL.center,
                    distance=4.0,
                    azimuth=math.radians(azimuth),
                    elevation=math.radians(elevation),
                    field_of_view=0.9,
                    num_pixels_x=500,
                    num_pixels_z=500,
                ),
                num_passes=NUM_PASSES,
            )
            ax = axs[row_index, column_index]
            ax.imshow(numpy.clip(picture, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_index == 0:
                ax.set_title(f"{azimuth:.0f}° around, {elevation:.0f}° up")
            if column_index == 0:
                ax.set_ylabel(backdrop_name)
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=120)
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
