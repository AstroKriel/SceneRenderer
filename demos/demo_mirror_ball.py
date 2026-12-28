## { SCRIPT
"""
Look at a ray traced mirror ball in front of a backdrop: explore it in a window, save a picture of it, or save an animation that goes around it.

Run it with `uv run demos/demo_mirror_ball.py`; `VIEW` chooses what it does. When the window closes, the script prints the view it was left at. Paste that into `CAMERA` to save it as a snapshot or an orbit, next to this script. Edit `BACKDROP` to try another one.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from huginn import manage_log

## local
from hlidskjalf.backdrop import Backdrop, BackdropNoise
from hlidskjalf.mirror_ball import MirrorBallScene
from hlidskjalf.scene_types import Ball, OrbitCamera
from hlidskjalf.views import camera_info, choose_view
from hlidskjalf.views.choose_view import Views

##
## === GLOBAL PARAMS
##

## a window to explore, one picture, or an animation; see `Views`
VIEW: Views = Views.INTERACTIVE
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False
OUTPUT_DIR: Path = Path(__file__).parent
NUM_PASSES: int = 8
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 0.0),
    distance=4.0,
    azimuth=0.0,
    elevation=0.2,
    field_of_view=0.7,
    num_pixels_x=800,
    num_pixels_z=600,
)
BACKDROP: Backdrop = Backdrop(
    zenith_color=(0.75, 0.88, 1.00),
    horizon_color=(0.10, 0.16, 0.30),
    noise=BackdropNoise(
        width=0.3,
        strength=0.25,
        seed=1,
    ),
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"showing a mirror ball; view: {VIEW.value}")
    last_camera = choose_view.show_scene(
        MirrorBallScene(
            ball=Ball(
                center=(0.0, 0.0, 0.0),
                radius=1.0,
            ),
            backdrop=BACKDROP,
        ),
        camera=CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="mirror_ball",
        num_passes=NUM_PASSES,
        show_camera_info=SHOW_CAMERA_INFO,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_note("to save this view, paste these lines into `CAMERA`, and change `VIEW`:")
        manage_log.log_return(camera_info.format_camera_lines(last_camera))
    else:
        manage_log.log_outcome(
            f"saved the {VIEW.value} in {OUTPUT_DIR}",
            status=manage_log.OutcomeStatus.SUCCESS,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
