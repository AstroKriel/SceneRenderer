## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## local
from hlidskjalf.backdrop import create_solid_backdrop
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.scenes.volumes import volume_scene

##
## === EXACT SOLUTION
##


def compute_exact_transmittances(
    impact_parameters: FloatArray,
) -> FloatArray:
    """Compute the transmittance through extinction `exp(-r^2)`, whose integral along a line is `sqrt(pi) * exp(-b^2)`."""
    return numpy.exp(-numpy.sqrt(numpy.pi) * numpy.exp(-impact_parameters**2))


##
## === GAUSSIAN CLOUD TEST
##


class TestVolumeScene:

    def __init__(
        self,
    ) -> None:
        self.box_half_width: float = 5.0
        self.cell_counts: list[int] = [16, 32, 64, 128]
        self.num_table_entries: int = 200_001
        self.expected_order: float = 2.0
        self.order_tolerance: float = 0.1

    def _make_scene(
        self,
        num_cells: int,
    ) -> volume_scene.VolumeScene:
        cell_width = 2.0 * self.box_half_width / num_cells
        cell_centers = (numpy.arange(num_cells) + 0.5) * cell_width - self.box_half_width
        x_positions, y_positions, z_positions = numpy.meshgrid(
            cell_centers,
            cell_centers,
            cell_centers,
            indexing="ij",
        )
        table_values = numpy.linspace(0.0, 1.0, self.num_table_entries)
        return volume_scene.VolumeScene(
            values=numpy.exp(-(x_positions**2 + y_positions**2 + z_positions**2)),
            box=Box(
                lower_corner=(-self.box_half_width, -self.box_half_width, -self.box_half_width),
                upper_corner=(self.box_half_width, self.box_half_width, self.box_half_width),
            ),
            transfer_table=volume_scene.TransferTable(
                value_bounds=(0.0, 1.0),
                colors=numpy.zeros((self.num_table_entries, 3)),
                extinctions=table_values,
            ),
            backdrop=create_solid_backdrop((1.0, 1.0, 1.0)),
        )

    def _compute_max_error(
        self,
        *,
        impact_parameters: FloatArray,
        num_cells: int,
    ) -> float:
        ray_origin = numpy.array([0.0, -10.0, 0.0])
        sin_angles = impact_parameters / 10.0
        ray_directions = numpy.stack(
            (sin_angles, numpy.sqrt(1.0 - sin_angles**2), numpy.zeros_like(sin_angles)),
            axis=1,
        )
        ray_colors = self._make_scene(num_cells).compute_ray_colors(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )
        exact_transmittances = compute_exact_transmittances(impact_parameters)
        return float(numpy.max(numpy.abs(ray_colors[:, 0] - exact_transmittances)))

    def _save_figure(
        self,
        errors: list[float],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "volume_scene_convergence.png"
        figure_path.parent.mkdir(exist_ok=True)
        fig, ax = mpl_plot.subplots()
        ax.loglog(self.cell_counts, errors, "o-", label="measured")
        reference_errors = [errors[0] * (self.cell_counts[0] / _count)**2 for _count in self.cell_counts]
        ax.loglog(self.cell_counts, reference_errors, "k--", label="second order")
        ax.set_xlabel("number of cells along each axis")
        ax.set_ylabel("largest error in transmittance")
        ax.legend()
        fig.savefig(figure_path, dpi=200)
        mpl_plot.close(fig)

    def run(
        self,
    ) -> None:
        impact_parameters = numpy.linspace(0.0, 2.0, 50)
        errors = [
            self._compute_max_error(
                impact_parameters=impact_parameters,
                num_cells=_num_cells,
            ) for _num_cells in self.cell_counts
        ]
        self._save_figure(errors)
        measured_order = float(numpy.log2(errors[-2] / errors[-1]))
        order_error = abs(measured_order - self.expected_order)
        assert order_error < self.order_tolerance, f"expected order {self.expected_order}; got {measured_order:.3f}."


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestVolumeScene().run()

## } V-TEST
