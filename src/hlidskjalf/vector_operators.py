## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import TypeAlias

## third-party
import numba

##
## === TYPE ALIASES
##

## a position, a direction or a colour; compiled loops handle a tuple faster than a small array
Vector: TypeAlias = tuple[float, float, float]

##
## === VECTORS
##


@numba.njit(error_model="numpy")
def compute_dot_product(
    f_vector: Vector,
    g_vector: Vector,
) -> float:
    return f_vector[0] * g_vector[0] + f_vector[1] * g_vector[1] + f_vector[2] * g_vector[2]


@numba.njit(error_model="numpy")
def add_scaled_vector(
    base_vector: Vector,
    added_vector: Vector,
    scale: float,
) -> Vector:
    return (
        base_vector[0] + scale * added_vector[0],
        base_vector[1] + scale * added_vector[1],
        base_vector[2] + scale * added_vector[2],
    )


@numba.njit(error_model="numpy")
def mirror_direction(
    direction: Vector,
    normal: Vector,
) -> Vector:
    """Reverse the part of the direction that is along the normal."""
    return add_scaled_vector(direction, normal, -2.0 * compute_dot_product(direction, normal))


@numba.njit(error_model="numpy")
def multiply_vectors(
    f_vector: Vector,
    g_vector: Vector,
) -> Vector:
    """Multiply component by component, as when a coloured surface tints light."""
    return (f_vector[0] * g_vector[0], f_vector[1] * g_vector[1], f_vector[2] * g_vector[2])


@numba.njit(error_model="numpy")
def blend_vectors(
    start_vector: Vector,
    end_vector: Vector,
    weight: float,
) -> Vector:
    """Move from `start_vector`, at weight 0, to `end_vector`, at weight 1."""
    return (
        start_vector[0] + weight * (end_vector[0] - start_vector[0]),
        start_vector[1] + weight * (end_vector[1] - start_vector[1]),
        start_vector[2] + weight * (end_vector[2] - start_vector[2]),
    )


## } MODULE
