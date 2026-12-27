## { SCRIPT
"""
Render a mirror ball in front of three backdrops, each seen from four sides.

Run it with `uv run demos/demo_backdrops.py`; the picture is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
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

## a sharper picture, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS: int = 500 if SAVE_TO_GALLERY else 250
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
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
                    num_pixels_x=NUM_PIXELS,
                    num_pixels_z=NUM_PIXELS,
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
    figure_path = OUTPUT_DIR / "backdrops.png"
    fig.savefig(figure_path, dpi=120)
    mpl_plot.close(fig)
    manage_log.log_outcome(
        f"saved {figure_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
