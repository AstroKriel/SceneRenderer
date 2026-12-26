## { MODULE

##
## === DEPENDENCIES
##

## local
from hlidskjalf.scene_types import FloatArray, OrbitCamera

##
## === ORBIT CAMERA
##


def compute_camera_position(
    camera: OrbitCamera,
) -> FloatArray:
    """Compute where the camera sits; shape (3,)."""
    raise NotImplementedError("step 4: `compute_camera_position` is yours to write.")


def create_camera_rays(
    camera: OrbitCamera,
) -> FloatArray:
    """
    Create one unit direction per pixel, through the pixel centre.

    The shape is (num_pixels_z * num_pixels_x, 3). Rows run from the top of the image to the bottom, and each row runs from left to right. Pixels are square.
    """
    raise NotImplementedError("step 5: `create_camera_rays` is yours to write.")


## } MODULE
