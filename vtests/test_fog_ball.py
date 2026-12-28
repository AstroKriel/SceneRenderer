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
from hlidskjalf import compute_intersections
from hlidskjalf.scene_types import Ball, FloatArray
from hlidskjalf.scenes.volumes import compute_transmittance

##
## === EXACT SOLUTION
##


def compute_exact_optical_depth(
    *,
    impact_parameters: FloatArray,
    ball: Ball,
    central_extinction: float,
) -> FloatArray:
    """Compute the optical depth through a ball with extinction `sigma_0 * (1 - r^2 / R^2)`."""
    half_chords = numpy.sqrt(ball.radius**2 - impact_parameters**2)
    return (4.0 / 3.0) * central_extinction * half_chords**3 / ball.radius**2


##
## === SOFT FOG BALL TEST
##


class TestFogBall:

    def __init__(
        self,
    ) -> None:
        self.ball: Ball = Ball(
            center=(0.0, 5.0, 0.0),
            radius=2.0,
        )
        self.central_extinction: float = 1.5
        self.step_counts: list[int] = [4, 8, 16, 32, 64]
        self.expected_order: float = 2.0
        self.order_tolerance: float = 0.05

    def _compute_extinction(
        self,
        positions: FloatArray,
    ) -> FloatArray:
        radii_squared = numpy.sum((positions - numpy.array(self.ball.center))**2, axis=1)
        return self.central_extinction * (1.0 - radii_squared / self.ball.radius**2)

    def _compute_max_error(
        self,
        *,
        impact_parameters: FloatArray,
        num_steps: int,
    ) -> float:
        ray_origin = numpy.zeros(3)
        distance_to_center = self.ball.center[1]
        sin_angles = impact_parameters / distance_to_center
        ray_directions = numpy.stack(
            [
                sin_angles,
                numpy.sqrt(1.0 - sin_angles**2),
                numpy.zeros_like(sin_angles),
            ],
            axis=1,
        )
        enter_distances, exit_distances = compute_intersections.compute_ball_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            ball=self.ball,
        )
        optical_depth = compute_transmittance.compute_optical_depth(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances=enter_distances,
            exit_distances=exit_distances,
            extinction_fn=self._compute_extinction,
            num_steps=num_steps,
        )
        exact_optical_depth = compute_exact_optical_depth(
            impact_parameters=impact_parameters,
            ball=self.ball,
            central_extinction=self.central_extinction,
        )
        transmittance = compute_transmittance.compute_transmittance(optical_depth)
        return float(numpy.max(numpy.abs(transmittance - numpy.exp(-exact_optical_depth))))

    def _save_figure(
        self,
        errors: list[float],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "fog_ball_convergence.png"
        figure_path.parent.mkdir(exist_ok=True)
        fig, ax = mpl_plot.subplots()
        ax.loglog(self.step_counts, errors, "o-", label="measured")
        reference_errors = [errors[0] * (self.step_counts[0] / _count)**2 for _count in self.step_counts]
        ax.loglog(self.step_counts, reference_errors, "k--", label="second order")
        ax.set_xlabel("number of steps")
        ax.set_ylabel("largest error in transmittance")
        ax.legend()
        fig.savefig(figure_path, dpi=200)
        mpl_plot.close(fig)

    def run(
        self,
    ) -> None:
        impact_parameters = numpy.linspace(0.0, 0.95 * self.ball.radius, 50)
        errors = [
            self._compute_max_error(
                impact_parameters=impact_parameters,
                num_steps=_num_steps,
            ) for _num_steps in self.step_counts
        ]
        self._save_figure(errors)
        measured_order = float(numpy.log2(errors[-2] / errors[-1]))
        order_error = abs(measured_order - self.expected_order)
        assert order_error < self.order_tolerance, f"expected order {self.expected_order}; got {measured_order:.3f}."


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestFogBall().run()

## } V-TEST
