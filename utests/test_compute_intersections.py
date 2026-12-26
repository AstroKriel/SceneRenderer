## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from hlidskjalf import compute_intersections
from hlidskjalf.scene_types import Ball

##
## === TEST SUITE
##

BALL: Ball = Ball(
    center=(0.0, 5.0, 0.0),
    radius=2.0,
)


class TestBallInterval(unittest.TestCase):

    def _check_interval(
        self,
        *,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        expected: tuple[float, float],
    ) -> None:
        enter_distances, exit_distances = compute_intersections.compute_ball_interval(
            ray_origin=numpy.array(origin),
            ray_directions=numpy.array([direction]),
            ball=BALL,
        )
        self.assertAlmostEqual(float(enter_distances[0]), expected[0])
        self.assertAlmostEqual(float(exit_distances[0]), expected[1])

    def test_ray_through_center(
        self,
    ) -> None:
        self._check_interval(
            origin=(0.0, 0.0, 0.0),
            direction=(0.0, 1.0, 0.0),
            expected=(3.0, 7.0),
        )

    def test_ray_off_center(
        self,
    ) -> None:
        half_chord = numpy.sqrt(3.0)
        self._check_interval(
            origin=(1.0, 0.0, 0.0),
            direction=(0.0, 1.0, 0.0),
            expected=(5.0 - half_chord, 5.0 + half_chord),
        )

    def test_origin_inside_ball(
        self,
    ) -> None:
        self._check_interval(
            origin=(0.0, 5.0, 0.0),
            direction=(0.0, 0.0, 1.0),
            expected=(0.0, 2.0),
        )

    def test_miss_and_ball_behind_have_no_path(
        self,
    ) -> None:
        enter_distances, exit_distances = compute_intersections.compute_ball_interval(
            ray_origin=numpy.zeros(3),
            ray_directions=numpy.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            ball=BALL,
        )
        numpy.testing.assert_allclose(exit_distances - enter_distances, 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
