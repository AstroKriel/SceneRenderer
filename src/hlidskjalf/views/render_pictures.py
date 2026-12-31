## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Iterable
from pathlib import Path

## third-party
import matplotlib.image as mpl_image
import numpy

from PIL import Image

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import (
    FloatArray,
    OrbitalCamera,
    Scene,
)

##
## === PICTURES
##


def render_picture(
    scene: Scene,
    *,
    orbital_camera: OrbitalCamera,
    num_passes: int = 1,
) -> FloatArray:
    """
    Render what the camera sees; shape (num_pixels_z, num_pixels_x, 3), with the top row first.

    Several passes are averaged, each with its rays in a different part of the pixel. This smooths edges, and any noise in the scene falls as one over the square root of `num_passes`.
    """
    validate_types.ensure_finite_int(
        param=num_passes,
        param_name="num_passes",
        require_positive=True,
        allow_zero=False,
    )
    summed_colors = numpy.zeros((orbital_camera.num_pixels_z * orbital_camera.num_pixels_x, 3))
    for pass_index in range(num_passes):
        summed_colors += scene.compute_ray_colors(
            ray_origin=create_camera_rays.compute_camera_position(orbital_camera),
            ray_directions=create_camera_rays.create_camera_rays(
                orbital_camera,
                pixel_shift=create_camera_rays.compute_pixel_shift(pass_index),
            ),
        )
    return (summed_colors / num_passes).reshape(orbital_camera.num_pixels_z, orbital_camera.num_pixels_x, 3)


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


def save_animation(
    pictures: Iterable[FloatArray],
    *,
    file_path: Path,
    num_seconds: float,
) -> None:
    """Save pictures as a GIF that takes `num_seconds` to play and then repeats; colours outside 0 to 1 are clipped."""
    if file_path.suffix != ".gif":
        raise ValueError(f"`file_path` must end in `.gif`; got `{file_path.name}`.")
    frames = [
        Image.fromarray(numpy.round(255.0 * numpy.clip(_picture, 0.0, 1.0)).astype(numpy.uint8))
        for _picture in pictures
    ]
    num_frames = len(frames)
    if num_frames == 0:
        raise ValueError("`pictures` must hold at least one picture.")
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    frames[0].save(
        file_path,
        save_all=True,
        append_images=frames[1:],
        duration=1000.0 * num_seconds / num_frames,
        loop=0,  # forever
    )


## } MODULE
