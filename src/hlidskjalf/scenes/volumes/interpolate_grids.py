## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba

from numpy.typing import NDArray

##
## === INTERPOLATION
##


@numba.njit(error_model="numpy")
def interpolate_values(
    values: NDArray[Any],
    cell_x: float,
    cell_y: float,
    cell_z: float,
) -> float:
    """
    Interpolate linearly between the eight nearest cell centres; hold the edge value beyond the last centre.

    Positions are counted in cells, with 0 at the centre of the first cell. It is compiled, so that other compiled loops can call it.
    """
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


## } MODULE
