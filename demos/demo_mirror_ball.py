## { SCRIPT
"""
Save an animation of a mirror ball seen from all the way around, which shows everything behind the viewer too.

Run it with `uv run demos/demo_mirror_ball.py`; the animation is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
from pathlib import Path

## third-party
import numpy
from PIL import Image

## personal
from huginn import manage_log

## local
from demo_mirror_ball_window import BACKDROP
from hlidskjalf import render_pictures
from hlidskjalf.mirror_ball import MirrorBallScene
from hlidskjalf.scene_types import Ball, OrbitCamera

##
## === GLOBAL PARAMS
##

## a larger, smoother animation, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 480 if SAVE_TO_GALLERY else 240
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
NUM_FRAMES: int = 48 if SAVE_TO_GALLERY else 24
ORBIT_SECONDS: float = 4.8
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 0.0),
    distance=4.0,
    azimuth=0.0,
    elevation=0.2,
    field_of_view=0.7,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=3 * NUM_PIXELS_X // 4,
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("rendering a mirror ball from all the way around")
    scene = MirrorBallScene(
        ball=Ball(
            center=CAMERA.target,
            radius=1.0,
        ),
        backdrop=BACKDROP,
    )
    frames: list[Image.Image] = []
    for frame_index in range(NUM_FRAMES):
        picture = render_pictures.render_picture(
            scene,
            camera=dataclasses.replace(CAMERA, azimuth=2.0 * math.pi * frame_index / NUM_FRAMES),
            num_passes=NUM_PASSES,
        )
        pixels = numpy.round(255.0 * numpy.clip(picture, 0.0, 1.0)).astype(numpy.uint8)
        frames.append(Image.fromarray(pixels))
    animation_path = OUTPUT_DIR / "mirror_ball.gif"
    frames[0].save(
        animation_path,
        save_all=True,
        append_images=frames[1:],
        duration=1000.0 * ORBIT_SECONDS / NUM_FRAMES,
        loop=0,  # forever
    )
    manage_log.log_outcome(
        f"saved {animation_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
