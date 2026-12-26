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

##
## === GLOBAL PARAMS
##

## once less than this fraction of light gets through, nothing behind can be seen
MIN_TRANSMITTANCE: float = 1e-3

##
## === COMPILED LOOPS
##


@numba.njit(error_model="numpy")
def _interpolate_values(
    values: NDArray[Any],
    cell_x: float,
    cell_y: float,
    cell_z: float,
) -> float:
    """Interpolate linearly between the eight nearest cell centres; hold the edge value beyond the last centre."""
    cell_x = min(max(cell_x, 0.0), values.shape[0] - 1.0)
    cell_y = min(max(cell_y, 0.0), values.shape[1] - 1.0)
    cell_z = min(max(cell_z, 0.0), values.shape[2] - 1.0)
    index_x = min(int(cell_x), values.shape[0] - 2)
    index_y = min(int(cell_y), values.shape[1] - 2)
    index_z = min(int(cell_z), values.shape[2] - 2)
    interpolated_value = 0.0
    for shift_x in range(2):
        weight_x = abs(1 - shift_x - (cell_x - index_x))
        for shift_y in range(2):
            weight_y = abs(1 - shift_y - (cell_y - index_y))
            for shift_z in range(2):
                weight_z = abs(1 - shift_z - (cell_z - index_z))
                corner_value = values[index_x + shift_x, index_y + shift_y, index_z + shift_z]
                interpolated_value += weight_x * weight_y * weight_z * corner_value
    return interpolated_value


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
            value = _interpolate_values(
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
