## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Mapping

##
## === WINDOW CONTROLS
##

_VIEW_CONTROLS: dict[str, str] = {
    "drag": "rotate",
    "right drag, arrow keys": "pan",
    "scroll": "zoom",
    "R": "back to the first view",
    "P": "show or hide performance stats",
}
_STOP_CONTROLS: dict[str, str] = {"escape": "stop"}


def describe_controls(
    extra_controls: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """
    Say what the mouse and keys do in the window of `view_scenes.SceneViewer`, by input, for a project to print.

    `extra_controls` are those that a project adds to the window; they are listed just before the one that stops it.
    """
    if extra_controls is None:
        extra_controls = {}
    return {
        **_VIEW_CONTROLS,
        **extra_controls,
        **_STOP_CONTROLS,
    }


## } MODULE
