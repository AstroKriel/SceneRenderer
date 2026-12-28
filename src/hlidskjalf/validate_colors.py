## { MODULE

##
## === DEPENDENCIES
##

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf.vector_operators import Vector

##
## === COLOUR CHECKS
##


def ensure_color(
    color: Vector,
    *,
    param_name: str = "<color>",
) -> None:
    """Ensure `color` is a tuple of red, green, and blue, each between 0 and 1."""
    validate_types.ensure_tuple_of_numbers(
        param=color,
        param_name=param_name,
        seq_length=3,
    )
    for channel_index, channel_value in enumerate(color):
        validate_types.ensure_in_bounds(
            param=channel_value,
            param_name=f"{param_name}[{channel_index}]",
            min_value=0.0,
            max_value=1.0,
        )


def ensure_light_color(
    color: Vector,
    *,
    param_name: str = "<color>",
) -> None:
    """Ensure `color` is a tuple of red, green, and blue, each finite and at least 0; light may be brighter than 1."""
    validate_types.ensure_tuple_of_numbers(
        param=color,
        param_name=param_name,
        seq_length=3,
    )
    for channel_index, channel_value in enumerate(color):
        validate_types.ensure_finite_scalar(
            param=channel_value,
            param_name=f"{param_name}[{channel_index}]",
            require_positive=True,
        )


## } MODULE
