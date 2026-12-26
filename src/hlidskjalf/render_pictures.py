## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.image as mpl_image
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import FloatArray, OrbitCamera, Scene

##
## === PICTURES
##


def render_picture(
    scene: Scene,
    *,
    camera: OrbitCamera,
) -> FloatArray:
    """Render what the camera sees; shape (num_pixels_z, num_pixels_x, 3), with the top row first."""
    ray_colors = scene.compute_ray_colors(
        ray_origin=create_camera_rays.compute_camera_position(camera),
        ray_directions=create_camera_rays.create_camera_rays(camera),
    )
    return ray_colors.reshape(camera.num_pixels_z, camera.num_pixels_x, 3)


def save_picture(
    picture: FloatArray,
    *,
    file_path: Path,
) -> None:
    """Save a picture, one pixel per ray; colours outside 0 to 1 are clipped."""
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    mpl_image.imsave(file_path, numpy.clip(picture, 0.0, 1.0))


## } MODULE
