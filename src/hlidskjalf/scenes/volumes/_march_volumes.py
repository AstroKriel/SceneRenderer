## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf.scenes.volumes import interpolate_grids

##
## === GLOBAL PARAMS
##

## once less than this fraction of light gets through, nothing behind can be seen
MIN_TRANSMITTANCE: float = 1e-3

##
## === COMPILED LOOPS
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def march_rays(
    values: NDArray[Any],
    lower_corner: NDArray[Any],
    cell_widths: NDArray[Any],
    ray_origin: NDArray[Any],
    ray_directions: NDArray[Any],
    enter_distances: NDArray[Any],
    exit_distances: NDArray[Any],
    table_bounds: tuple[float, float],
    color_table: NDArray[Any],
    extinction_table: NDArray[Any],
    step_length: float,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Add up the light given off along each ray, front to back; return it with the transmittance that is left."""
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    transmittances = numpy.ones(num_rays)
    max_table_index = extinction_table.shape[0] - 1
    table_scale = max_table_index / (table_bounds[1] - table_bounds[0])
    for ray_index in numba.prange(num_rays):
        path_length = exit_distances[ray_index] - enter_distances[ray_index]
        num_steps = int(numpy.ceil(path_length / step_length))
        transmittance = 1.0
        for step_index in range(num_steps):
            step_size = path_length / num_steps
            distance = enter_distances[ray_index] + (step_index + 0.5) * step_size
            ## cell centres sit half a cell inside the box
            value = interpolate_grids.interpolate_values(
                values,
                (ray_origin[0] + distance * ray_directions[ray_index, 0] - lower_corner[0]) / cell_widths[0] -
                0.5,
                (ray_origin[1] + distance * ray_directions[ray_index, 1] - lower_corner[1]) / cell_widths[1] -
                0.5,
                (ray_origin[2] + distance * ray_directions[ray_index, 2] - lower_corner[2]) / cell_widths[2] -
                0.5,
            )
            table_position = (value - table_bounds[0]) * table_scale
            table_index = int(
                min(
                    max(table_position + 0.5, 0.0),
                    max_table_index,
                ),
            )
            step_opacity = 1.0 - numpy.exp(-extinction_table[table_index] * step_size)
            for channel_index in range(3):
                ray_colors[ray_index, channel_index] += (
                    transmittance * step_opacity * color_table[table_index, channel_index]
                )
            transmittance *= 1.0 - step_opacity
            if transmittance < MIN_TRANSMITTANCE:
                break
        transmittances[ray_index] = transmittance
    return ray_colors, transmittances


## } MODULE
