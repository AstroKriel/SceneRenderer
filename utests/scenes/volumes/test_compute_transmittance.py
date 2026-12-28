## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.volumes import compute_transmittance

##
## === TEST SUITE
##


def compute_linear_extinction(
    positions: FloatArray,
) -> FloatArray:
    return 0.5 * positions[:, 1]


class TestOpticalDepth(unittest.TestCase):

    def test_linear_extinction_is_exact(
        self,
    ) -> None:
        ## integral of y / 2 from 1 to 3 = 2; the midpoint rule is exact for a straight line
        optical_depth = compute_transmittance.compute_optical_depth(
            ray_origin=numpy.zeros(3),
            ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
            enter_distances=numpy.array([1.0]),
            exit_distances=numpy.array([3.0]),
            extinction_fn=compute_linear_extinction,
            num_steps=4,
        )
        numpy.testing.assert_allclose(optical_depth, [2.0])

    def test_empty_path_is_clear(
        self,
    ) -> None:
        optical_depth = compute_transmittance.compute_optical_depth(
            ray_origin=numpy.zeros(3),
            ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
            enter_distances=numpy.array([1.0]),
            exit_distances=numpy.array([1.0]),
            extinction_fn=compute_linear_extinction,
            num_steps=4,
        )
        numpy.testing.assert_allclose(optical_depth, [0.0])


class TestTransmittance(unittest.TestCase):

    def test_known_values(
        self,
    ) -> None:
        transmittance = compute_transmittance.compute_transmittance(numpy.array([0.0, numpy.log(2.0)]))
        numpy.testing.assert_allclose(transmittance, [1.0, 0.5])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
