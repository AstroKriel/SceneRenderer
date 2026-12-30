## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from hlidskjalf.scene_types import FloatArray, OrbitalCamera

##
## === CAMERA AXES
##


def compute_camera_axes(
    orbital_camera: OrbitalCamera,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute the unit vectors that point right, forward, and up from the camera."""
    sin_azimuth = numpy.sin(orbital_camera.azimuth)
    cos_azimuth = numpy.cos(orbital_camera.azimuth)
    sin_elevation = numpy.sin(orbital_camera.elevation)
    cos_elevation = numpy.cos(orbital_camera.elevation)
    ## right depends only on the azimuth, so it stays defined when the camera looks straight down
    right = numpy.array([cos_azimuth, sin_azimuth, 0.0])
    forward = numpy.array([-sin_azimuth * cos_elevation, cos_azimuth * cos_elevation, -sin_elevation])
    up = numpy.cross(right, forward)
    return right, forward, up


##
## === ORBITAL CAMERA
##


def compute_camera_position(
    orbital_camera: OrbitalCamera,
) -> FloatArray:
    """Compute where the camera sits; shape (3,)."""
    _, forward, _ = compute_camera_axes(orbital_camera)
    return numpy.array(orbital_camera.target) - orbital_camera.distance * forward


def compute_pixel_shift(
    pass_index: int,
) -> tuple[float, float]:
    """
    Compute where in the pixel the rays of one pass go; the first pass uses the centre.

    Multiples of these two numbers, keeping only the fractional part, fill a square evenly however many are used (the R2 sequence).
    """
    return (
        (0.5 + 0.7548776662466927 * pass_index) % 1.0 - 0.5,
        (0.5 + 0.5698402909980532 * pass_index) % 1.0 - 0.5,
    )


def create_camera_rays(
    orbital_camera: OrbitalCamera,
    *,
    pixel_shift: tuple[float, float] = (0.0, 0.0),
) -> FloatArray:
    """
    Create one unit direction per pixel, through the pixel centre.

    `pixel_shift` moves every ray right and up by that fraction of a pixel. Averaging pictures with different shifts smooths jagged edges.

    The shape is (num_pixels_z * num_pixels_x, 3). Rows run from the top of the image to the bottom, and each row runs from left to right. Pixels are square.
    """
    right, forward, up = compute_camera_axes(orbital_camera)
    ## the image plane sits one unit in front of the camera
    pixel_width = 2.0 * numpy.tan(0.5 * orbital_camera.field_of_view) / orbital_camera.num_pixels_z
    pixel_indices_x = numpy.arange(orbital_camera.num_pixels_x)
    pixel_indices_z = numpy.arange(orbital_camera.num_pixels_z)
    offsets_right = (pixel_indices_x + 0.5 + pixel_shift[0] - 0.5 * orbital_camera.num_pixels_x) * pixel_width
    offsets_up = (0.5 * orbital_camera.num_pixels_z - pixel_indices_z - 0.5 + pixel_shift[1]) * pixel_width
    ray_directions: FloatArray = (
        forward + offsets_up[:, numpy.newaxis, numpy.newaxis] * up +
        offsets_right[numpy.newaxis, :, numpy.newaxis] * right
    ).reshape(-1, 3)
    ray_lengths: FloatArray = numpy.linalg.norm(
        ray_directions,
        axis=1,
        keepdims=True,
    )
    return ray_directions / ray_lengths


## } MODULE
