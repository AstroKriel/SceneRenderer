## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import (
    layer_errors,
    validate_arrays,
    validate_types,
)

## local
from hlidskjalf import compute_intersections
from hlidskjalf.backdrop import Backdrop, create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.scenes.volumes import _march_volumes
from hlidskjalf.scenes.volumes.wireframe import Wireframe, compute_wireframe_distances

##
## === GLOBAL PARAMS
##

BLACK_BACKDROP: Backdrop = create_solid_backdrop((0.0, 0.0, 0.0))

##
## === DATA TYPES
##


@dataclass(frozen=True)
class TransferTable:
    """
    What colour and extinction each value has, sampled evenly between two bounds; a value outside them looks like the nearest bound.

    Fields
    ---
    - `value_bounds`:
        The values of the first and last entry, in increasing order.

    - `colors`:
        Shape (num_entries, 3); red, green, and blue between 0 and 1.

    - `extinctions`:
        Shape (num_entries,); not negative, in inverse length.
    """

    value_bounds: tuple[float, float]
    colors: FloatArray
    extinctions: FloatArray

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_ordered_pair(
            param=self.value_bounds,
            param_name="value_bounds",
            strict_ordering=True,
        )
        num_entries = self.extinctions.shape[0]
        if num_entries < 2 or self.colors.shape != (num_entries, 3):
            raise ValueError(
                "`colors` must have shape (num_entries, 3) and `extinctions` (num_entries,), with at least 2"
                f" entries; got {self.colors.shape} and {self.extinctions.shape}.",
            )
        validate_arrays.ensure_nonnegative_array(
            array=self.extinctions,
            param_name="extinctions",
        )


@dataclass(frozen=True)
class VolumeScene:
    """
    Values on a uniform grid that glow and block light, seen against a backdrop.

    Fields
    ---
    - `values`:
        Shape (num_cells_x, num_cells_y, num_cells_z), at least 2 along each axis; one value per cell centre, all finite.

    - `box`:
        The outer edges of the grid.

    - `steps_per_cell`:
        How many times a ray samples the grid as it crosses the narrowest side of a cell.

    - `wireframe`:
        Lines along the edges of `box`, dimmed by whatever is in front of them; `None` draws none.
    """

    values: NDArray[Any]
    box: Box
    transfer_table: TransferTable
    backdrop: Backdrop = BLACK_BACKDROP
    steps_per_cell: float = 1.0
    wireframe: Wireframe | None = None

    def __post_init__(
        self,
    ) -> None:
        if self.values.ndim != 3:
            grid_is_valid = False
        else:
            grid_is_valid = min(self.values.shape) >= 2
        if not grid_is_valid:
            raise ValueError(
                f"`values` must be 3D with at least 2 cells along each axis; got shape {self.values.shape}.",
            )
        validate_types.ensure_finite_scalar(
            param=self.steps_per_cell,
            param_name="steps_per_cell",
            require_positive=True,
            allow_zero=False,
        )
        try:
            validate_arrays.ensure_finite_array(
                array=self.values,
                param_name="values",
            )
        except ValueError as error:
            raise ValueError(
                layer_errors.add_context(
                    context=(
                        "cannot render `values`; NaN and infinite values have no colour. Find out why they are there, or"
                        " replace them in your own script."
                    ),
                    caused_by=error,
                ),
            ) from error

    @cached_property
    def cell_widths(
        self,
    ) -> FloatArray:
        box_lengths = numpy.array(self.box.upper_corner) - numpy.array(self.box.lower_corner)
        return box_lengths / numpy.array(self.values.shape)

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour that arrives along each ray; shape (num_rays, 3)."""
        enter_distances, exit_distances = compute_intersections.compute_box_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            box=self.box,
        )
        background_colors = self.backdrop.compute_colors(ray_directions)
        if self.wireframe is not None:
            wireframe_distances = compute_wireframe_distances(
                ray_origin=ray_origin,
                ray_directions=ray_directions,
                box=self.box,
                line_width=self.wireframe.line_width,
            )
            ## a line is solid, so the ray ends there: only what lies in front of it can dim it
            exit_distances = numpy.clip(wireframe_distances, enter_distances, exit_distances)
            background_colors[numpy.isfinite(wireframe_distances)] = self.wireframe.color
        ray_colors, transmittances = _march_volumes.march_rays(
            values=self.values,
            lower_corner=numpy.array(self.box.lower_corner),
            cell_widths=self.cell_widths,
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances=enter_distances,
            exit_distances=exit_distances,
            table_bounds=self.transfer_table.value_bounds,
            color_table=self.transfer_table.colors,
            extinction_table=self.transfer_table.extinctions,
            step_length=float(numpy.min(self.cell_widths)) / self.steps_per_cell,
        )
        return ray_colors + transmittances[:, numpy.newaxis] * background_colors


## } MODULE
