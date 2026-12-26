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
    num_passes: int = 1,
) -> FloatArray:
    """
    Render what the camera sees; shape (num_pixels_z, num_pixels_x, 3), with the top row first.

    Several passes are averaged, each with its rays in a different part of the pixel. This smooths edges, and any noise in the scene falls as one over the square root of `num_passes`.
    """
    if num_passes < 1:
        raise ValueError(f"`num_passes` must be at least 1; got {num_passes}.")
    summed_colors = numpy.zeros((camera.num_pixels_z * camera.num_pixels_x, 3))
    for pass_index in range(num_passes):
        summed_colors += scene.compute_ray_colors(
            ray_origin=create_camera_rays.compute_camera_position(camera),
            ray_directions=create_camera_rays.create_camera_rays(
                camera,
                pixel_shift=create_camera_rays.compute_pixel_shift(pass_index),
            ),
        )
    return (summed_colors / num_passes).reshape(camera.num_pixels_z, camera.num_pixels_x, 3)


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
