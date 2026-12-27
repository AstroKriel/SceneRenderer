## { SCRIPT
"""
Open a window on a mirror ball in front of a backdrop; edit `BACKDROP` to try another one.

Run it with `uv run demos/demo_mirror_ball_window.py`. The first picture takes a few seconds, while the loops compile.
"""

##
## === DEPENDENCIES
##

## personal
from huginn import manage_log

## local
from hlidskjalf import view_scenes
from hlidskjalf.backdrop import Backdrop, BackdropNoise
from hlidskjalf.mirror_ball import MirrorBallScene
from hlidskjalf.scene_types import Ball, OrbitCamera

##
## === GLOBAL PARAMS
##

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
    manage_log.log_task("opening a mirror ball; press escape to stop")
    viewer = view_scenes.SceneViewer(
        MirrorBallScene(
            ball=Ball(
                center=(0.0, 0.0, 0.0),
                radius=1.0,
            ),
            backdrop=BACKDROP,
        ),
        camera=OrbitCamera(
            target=(0.0, 0.0, 0.0),
            distance=4.0,
            azimuth=0.0,
            elevation=0.2,
            field_of_view=0.9,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        num_passes=8,
        title="mirror ball",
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
