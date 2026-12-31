## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

from matplotlib import ticker as mpl_ticker

## personal (remote)
from saga import (
    annotate_panel,
    box_positions,
    manage_figure,
    style_figure,
)

##
## === CONVERGENCE FIGURE
##


def save_convergence_figure(
    *,
    resolutions: list[int],
    errors: list[float],
    expected_order: float,
    resolution_label: str,
    figure_path: Path,
) -> None:
    """Save how the largest error falls with resolution, over a line that starts at the first error and falls at the expected order."""
    figure, panel = manage_figure.create_figure(
        figure_layout=style_figure.HALF_PAGE_FIGURE_LAYOUT,
        panel_aspect_ratio=1.0,
    )
    refinements = numpy.array(resolutions) / resolutions[0]
    panel.plot(
        resolutions,
        errors[0] * refinements**(-expected_order),
        color="black",
        linestyle="--",
    )
    panel.plot(
        resolutions,
        errors,
        color="orangered",
        linestyle="",
        marker="o",
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    ## the ticks that a log axis picks by itself overlap over such a short range
    panel.set_xticks(resolutions, labels=[str(_resolution) for _resolution in resolutions])
    panel.xaxis.set_minor_locator(mpl_ticker.NullLocator())
    panel.set_xlabel(resolution_label)
    panel.set_ylabel("largest error in transmittance")
    annotate_panel.add_custom_legend(
        panel=panel,
        artists=["o", "--"],
        labels=["measured", f"order {expected_order:g}"],
        colors=["orangered", "black"],
        anchor_point_fraction=(1.0, 1.0),
        anchor_at_corner=box_positions.Positions.Corner.TopRight,
    )
    figure_path.parent.mkdir(exist_ok=True)
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=figure_path,
    )


## } MODULE
